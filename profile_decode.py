#!/usr/bin/env python
"""Profile decode: wall time with/without per-block syncs + top GPU kernels."""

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

MODEL = os.path.expanduser("~/storage/models/nemochonk-nano-95b")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    numerics = sys.argv[1] if len(sys.argv) > 1 else "mxfp8"
    cfg = Config.load(os.path.join(MODEL, "params.json"))
    st = SafeTensors(MODEL)
    tok = Tekken(os.path.join(MODEL, "tekken.json"))
    m = NemoChonk(cfg, st, numerics=Numerics(numerics), log=lambda s: print(s, file=sys.stderr))
    free, _ = torch.cuda.mem_get_info()
    m.init_expert_cache(int((free - 2 * 2**30) // 3342336), 0,
                        pack=os.path.join(HERE, "weights", "experts.bin"))
    prof = json.load(open(os.path.join(HERE, "weights", "profile_bench.json")))
    m.experts.warm([(a, b) for a, b, _ in prof])
    ids = tok.encode("The history of the printing press begins in the fifteenth century, when")
    state = m.new_state(512)
    logits = m.forward(torch.tensor(ids), state)[-1]
    nxt = int(logits.argmax())
    for sync in (True, False):
        m.sync = sync
        m.experts.stats.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 16
        for _ in range(n):
            nxt = int(m.forward(torch.tensor([nxt]), state)[-1].argmax())
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        print(f"sync={sync}: {dt * 1e3:.1f} ms/token ({1 / dt:.2f} tok/s) "
              f"{m.experts.stats.summary()}")
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(3):
            nxt = int(m.forward(torch.tensor([nxt]), state)[-1].argmax())
        torch.cuda.synchronize()
    ka = p.key_averages()
    gpu_total = sum(e.self_device_time_total for e in ka) / 3 / 1e3
    n_kernels = sum(e.count for e in ka if e.self_device_time_total > 0) / 3
    print(f"GPU busy {gpu_total:.1f} ms/token over ~{n_kernels:.0f} kernel launches/token")
    print(ka.table(sort_by="self_device_time_total", row_limit=18, max_name_column_width=60))


if __name__ == "__main__":
    main()
