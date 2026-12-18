#!/usr/bin/env python
"""NemoChonk engine CLI.

  run.py generate --prompt "The capital of France is" -n 32
  run.py chat --prompt "How many primes are below 100?" --reasoning low -n 256
  run.py ppl --file text.txt            # teacher-forced perplexity
  run.py bench --prompt-len 64 -n 64    # TTFT / decode tok/s / memory / hit rate
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nemochonk.config import Config  # noqa: E402
from nemochonk.model import NemoChonk, Numerics  # noqa: E402
from nemochonk.st import SafeTensors  # noqa: E402
from nemochonk.tokenizer import Tekken  # noqa: E402

DEFAULT_MODEL = os.path.expanduser("~/storage/models/nemochonk-nano-95b")


def auto_slots(reserve_gib: float) -> int:
    """Expert slots that fit in free VRAM after resident weights, minus a reserve."""
    free, _ = torch.cuda.mem_get_info()
    per = 3342336
    return max(64, int((free - reserve_gib * 2**30) // per))


def mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def sample(logits: torch.Tensor, temperature: float, min_p: float) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    p = torch.softmax(logits.float() / temperature, -1)
    if min_p > 0:
        p = torch.where(p >= min_p * p.max(), p, torch.zeros_like(p))
        p = p / p.sum()
    return int(torch.multinomial(p, 1).item())


def generate(m: NemoChonk, tok: Tekken, ids: list[int], n: int, temperature=0.0,
             min_p=0.0, stream=True, stop_eos=True):
    state = m.new_state(max_len=len(ids) + n + 8)
    t0 = time.perf_counter()
    logits = m.forward(torch.tensor(ids), state)[-1]
    ttft = time.perf_counter() - t0
    m.prefill_timers = dict(m.timers.t)
    m.prefill_expert_stats = m.experts.stats.summary() if m.experts else None
    m.timers.t.clear()
    if m.experts is not None:
        m.experts.stats.reset()
    out: list[int] = []
    t1 = time.perf_counter()
    printed = b""
    for i in range(n):
        nxt = sample(logits, temperature, min_p)
        out.append(nxt)
        if stream:
            b = tok.decode_bytes(out)
            try:
                s = b[len(printed):].decode("utf-8")
                print(s, end="", flush=True)
                printed = b
            except UnicodeDecodeError:
                pass
        if stop_eos and nxt == tok.eos:
            break
        if i == n - 1:
            break
        logits = m.forward(torch.tensor([nxt]), state)[-1]
    dt = time.perf_counter() - t1
    if stream:
        print()
    return out, ttft, dt


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "chat", "ppl", "bench"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--numerics", default="mxfp8", choices=["mxfp8", "bf16"])
    ap.add_argument("--expert-slots", type=int, default=-1,
                    help="VRAM expert cache slots (3.34 MB each); -1 = fill free VRAM")
    ap.add_argument("--vram-reserve", type=float, default=2.0, help="GiB kept free")
    ap.add_argument("--host-cache-gb", type=float, default=-1,
                    help="host-RAM expert tier size; -1 = min(8, MemAvailable - --ram-reserve)")
    ap.add_argument("--ram-reserve", type=float, default=10.0, help="GiB of RAM left free")
    ap.add_argument("--expert-pack", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "weights", "experts.bin"),
                    help="repacked experts file (repack_experts.py); used if it exists")
    ap.add_argument("--blocks", type=int, default=None, help="run only the first N blocks")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--system", default=None)
    ap.add_argument("--reasoning", default="low", choices=["low", "high", "max"])
    ap.add_argument("--file", default=None)
    ap.add_argument("-n", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--warm-profile", default=None,
                    help="JSON list of [block, expert] to preload into VRAM")
    ap.add_argument("--save-profile", default=None,
                    help="write expert routing counts to this JSON after the run")
    ap.add_argument("--json", default=None, help="write benchmark results here")
    args = ap.parse_args()

    tok = Tekken(os.path.join(args.model, "tekken.json"))

    cfg = Config.load(os.path.join(args.model, "params.json"))
    st = SafeTensors(args.model)
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    log = lambda s: print(s, file=sys.stderr)  # noqa: E731
    m = NemoChonk(cfg, st, device=dev, numerics=Numerics(args.numerics),
                  expert_slots=0, n_blocks=args.blocks, log=log)
    if dev == "cuda" and m.moe_subs:
        slots = args.expert_slots if args.expert_slots > 0 else auto_slots(args.vram_reserve)
        total = len(m.moe_subs) * cfg.n_experts
        slots = min(slots, total)
        if args.host_cache_gb < 0:
            args.host_cache_gb = max(0.0, min(8.0, mem_available_gib() - args.ram_reserve))
        host = min(int(args.host_cache_gb * 2**30 // 3342336), total - slots)
        t0 = time.perf_counter()
        pack = args.expert_pack if args.expert_pack and os.path.exists(args.expert_pack) else None
        m.init_expert_cache(slots, host, pack=pack)
        log(f"[load] expert source: {pack or 'safetensors (' + args.model + ')'}")
        log(f"[load] expert cache: VRAM {slots} slots ({slots * 3342336 / 2**30:.1f} GiB, "
            f"{slots / total:.1%}) + host RAM {host} slots ({host * 3342336 / 2**30:.1f} GiB, "
            f"{host / total:.1%}) [{time.perf_counter() - t0:.1f}s]")
        if args.warm_profile:
            with open(args.warm_profile) as f:
                prof = json.load(f)
            t0 = time.perf_counter()
            n = m.experts.warm([(k[0], k[1]) for k in prof])
            log(f"[load] warmed {n} experts in {time.perf_counter() - t0:.1f}s "
                f"{m.experts.stats.summary()}")
            m.experts.stats.reset()
    if args.save_profile:
        m.route_log = []

    if args.cmd in ("generate", "chat"):
        ids = tok.chat(args.prompt, args.system, args.reasoning) if args.cmd == "chat" \
            else tok.encode(args.prompt)
        print(f"[prompt] {len(ids)} tokens", file=sys.stderr)
        if args.cmd == "generate":
            print(args.prompt, end="", flush=True)
        out, ttft, dt = generate(m, tok, ids, args.n, args.temperature, args.min_p)
        n = len(out)
        log(f"[perf] TTFT {ttft:.2f}s | {n} tokens in {dt:.2f}s = "
            f"{(n - 1) / dt if n > 1 and dt > 0 else float('nan'):.3f} tok/s decode")
        if m.experts is not None:
            log(f"[experts] {m.experts.stats.summary()}")
    elif args.cmd == "ppl":
        text = open(args.file).read() if args.file else args.prompt
        ids = tok.encode(text)
        state = m.new_state(max_len=len(ids) + 8)
        t0 = time.perf_counter()
        logits = m.forward(torch.tensor(ids), state, all_logits=True)
        lp = torch.log_softmax(logits[:-1].float(), -1)
        tgt = torch.tensor(ids[1:], device=lp.device)
        nll = -lp.gather(1, tgt[:, None]).squeeze(1)
        top1 = (lp.argmax(-1) == tgt).float().mean().item()
        res = {"tokens": len(ids), "nll": nll.mean().item(),
               "ppl": float(torch.exp(nll.mean()).item()), "top1_acc": top1,
               "seconds": time.perf_counter() - t0, "numerics": args.numerics}
        print(json.dumps(res))
        if args.json:
            with open(args.json, "w") as f:
                json.dump({**res, "nll_per_token": nll.tolist()}, f)
    elif args.cmd == "bench":
        base = ("The history of the printing press begins in the fifteenth century, when "
                "Johannes Gutenberg combined movable metal type, oil-based ink and a "
                "screw press into a practical system for producing books. ")
        ids = tok.encode(base * 20)[: args.prompt_len]
        if m.experts is not None:
            m.experts.stats.reset()
        m.timers.t.clear()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        out, ttft, dt = generate(m, tok, ids, args.n, stream=False, stop_eos=False)
        res = {
            "prompt_tokens": len(ids), "gen_tokens": len(out),
            "ttft_s": round(ttft, 3),
            "decode_tok_s": round((len(out) - 1) / dt, 4) if len(out) > 1 else None,
            "decode_s_per_tok": round(dt / max(1, len(out) - 1), 3),
            "peak_rss_GiB": round(peak_rss_gib(), 2),
            "peak_vram_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0,
            "expert_cache_prefill": m.prefill_expert_stats,
            "expert_cache_decode": m.experts.stats.summary() if m.experts else None,
            "expert_slots": m.experts.n_slots if m.experts else 0,
            "host_slots": m.experts.host_slots if m.experts else 0,
            "timers_prefill_s": {k: round(v, 3) for k, v in m.prefill_timers.items()},
            "timers_decode_ms_per_tok": {k: round(1000 * v / max(1, len(out) - 1), 2)
                                         for k, v in m.timers.t.items()},
            "numerics": args.numerics,
            "text": tok.decode(out),
        }
        print(json.dumps(res, indent=1))
        if args.json:
            with open(args.json, "w") as f:
                json.dump(res, f, indent=1)
    if args.save_profile and m.route_log is not None:
        counts: dict = {}
        for blk, ids_ in m.route_log:
            for row in ids_:
                for e in row:
                    counts[(blk, e)] = counts.get((blk, e), 0) + 1
        prof = sorted(counts, key=lambda k: -counts[k])
        with open(args.save_profile, "w") as f:
            json.dump([list(k) + [counts[k]] for k in prof], f)
        log(f"[profile] {len(prof)} distinct experts written to {args.save_profile}")


if __name__ == "__main__":
    main()
