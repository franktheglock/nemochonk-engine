#!/usr/bin/env python
"""Validate the GPU engine against the CPU fp32 reference path, block by block.

Both runs use identical semantics; the CPU path computes every matmul in fp32 from
the raw checkpoint (mmap'd BF16 trunk, MXFP4 experts dequantized in fp32), the GPU
path uses BF16 GEMMs, the Triton fused MXFP4 GEMV, and VRAM expert caching.
Comparing per-block residual streams localizes any divergence to one block.

  validate.py --prompt "..." [--blocks N] [--numerics bf16|mxfp8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nemochonk.config import Config  # noqa: E402
from nemochonk.model import NemoChonk, Numerics  # noqa: E402
from nemochonk.st import SafeTensors  # noqa: E402
from nemochonk.tokenizer import Tekken  # noqa: E402

DEFAULT_MODEL = os.path.expanduser("~/storage/models/nemochonk-nano-95b")
PACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "experts.bin")


def run(device, cfg, st, ids, numerics, blocks, slots, decode_tokens):
    m = NemoChonk(cfg, st, device=device, numerics=Numerics(numerics), n_blocks=blocks,
                  log=lambda s: print(f"  [{device}] {s}", file=sys.stderr))
    pack = PACK if os.path.exists(PACK) else None
    if m.moe_subs:
        m.init_expert_cache(slots if device == "cuda" else 0, pack=pack)
    m.trace = {}
    m.route_log = []
    state = m.new_state(len(ids) + decode_tokens + 4)
    t0 = time.perf_counter()
    out = m.forward(torch.tensor(ids), state, all_logits=True)
    traces = [dict(m.trace)]
    # also exercise the decode path (fused kernel on GPU) for a few forced tokens
    dec = []
    for t in range(decode_tokens):
        m.trace = {}
        nxt = int(out[-1].argmax()) if blocks is None or blocks >= cfg.n_blocks else 1000 + t
        nxt = forced[t] if forced is not None and t < len(forced) else nxt
        o = m.forward(torch.tensor([nxt]), state, all_logits=True)
        dec.append((nxt, o.float().cpu()))
        traces.append(dict(m.trace))
        out = o
    dt = time.perf_counter() - t0
    print(f"  [{device}] forward done in {dt:.1f}s", file=sys.stderr)
    run.routes = (m.route_log, m.route_margins)
    return out, traces, dec


forced = None


def main():
    global forced
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default="The capital of France is Paris. The capital of Germany is")
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--numerics", default="bf16")
    ap.add_argument("--slots", type=int, default=4000)
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    cfg = Config.load(os.path.join(args.model, "params.json"))
    st = SafeTensors(args.model)
    tok = Tekken(os.path.join(args.model, "tekken.json"))
    ids = tok.encode(args.prompt)
    print(f"prompt: {len(ids)} tokens", file=sys.stderr)

    g_out, g_tr, g_dec = run("cuda", cfg, st, ids, args.numerics, args.blocks, args.slots,
                             args.decode)
    forced = [t for t, _ in g_dec]  # make the CPU run decode the same tokens
    torch.cuda.empty_cache()
    g_routes = run.routes
    c_out, c_tr, c_dec = run("cpu", cfg, st, ids, args.numerics, args.blocks, 0, args.decode)
    c_routes = run.routes
    flips, total, flip_margins, all_margins = 0, 0, [], []
    for (gb, gids), (cb, cids), (_, cm) in zip(g_routes[0], c_routes[0], c_routes[1]):
        assert gb == cb
        for gi, ci, mg in zip(gids, cids, cm):
            total += 1
            all_margins.append(mg)
            if set(gi) != set(ci):
                flips += 1
                flip_margins.append(mg)
    import statistics
    route_res = {"token_block_routings": total, "differing_top10_sets": flips,
                 "cpu_margin_at_flips": [round(x, 5) for x in sorted(flip_margins)],
                 "median_margin_overall": round(statistics.median(all_margins), 5)}
    print("routing:", route_res)

    def cos(a, b):
        a, b = a.flatten().double(), b.flatten().double()
        return float((a @ b) / (a.norm() * b.norm()))

    res = {"prompt_tokens": len(ids), "numerics": args.numerics, "steps": [],
           "routing": route_res}
    for step, (gt, ct) in enumerate(zip(g_tr, c_tr)):
        rows = []
        for blk in sorted(gt):
            a, b = gt[blk], ct[blk]
            rel = float((a - b).norm() / b.norm())
            rows.append({"block": blk, "cos": round(cos(a, b), 6), "rel_err": round(rel, 5)})
        res["steps"].append(rows)
        jumps = sorted(range(1, len(rows)), key=lambda i: rows[i]["rel_err"] - rows[i - 1]["rel_err"])[-2:]
        for i in jumps:
            blk = rows[i]["block"]
            a, b = gt[blk], ct[blk]
            per_tok = ((a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)).tolist()
            norms = b.flatten(1).norm(dim=1).tolist()
            res.setdefault("jumps", []).append({"step": step, "block": blk,
                                                "per_token_rel": [round(x, 4) for x in per_tok],
                                                "per_token_norm": [round(x, 1) for x in norms]})
            print(f"  step {step} block {blk}: per-token rel {[round(x, 3) for x in per_tok]}"
                  f" norms {[round(x) for x in norms]}")
        worst = min(rows, key=lambda r: r["cos"])
        print(f"step {step} ({'prefill' if step == 0 else 'decode'}): worst block "
              f"{worst['block']} cos={worst['cos']} rel={worst['rel_err']}; last block "
              f"cos={rows[-1]['cos']} rel={rows[-1]['rel_err']}")
    if args.blocks is None or args.blocks >= cfg.n_blocks:
        g, c = g_out.float().cpu(), c_out.float().cpu()
        pre_g = g_tr  # noqa: F841
        res["final_logits_cos"] = cos(g, c)
        res["final_top1_agree"] = float((g.argmax(-1) == c.argmax(-1)).float().mean())
        top5 = torch.topk(c[-1], 5)
        res["cpu_top5_last"] = [(tok.decode([i]), round(float(v), 3)) for v, i in
                                zip(top5.values.tolist(), top5.indices.tolist())]
        top5g = torch.topk(g[-1], 5)
        res["gpu_top5_last"] = [(tok.decode([i]), round(float(v), 3)) for v, i in
                                zip(top5g.values.tolist(), top5g.indices.tolist())]
        print(json.dumps({k: v for k, v in res.items() if k != "steps"}, ensure_ascii=False))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
