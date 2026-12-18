#!/usr/bin/env python
"""Repack the routed MXFP4 experts into one flat file on fast storage (NVMe).

Record layout: for MoE block order i (0..27) and expert e (0..511), record
r = i*512 + e lives at byte offset r * 3342336 and holds the four tensors back to
back, byte-identical to the checkpoint:
    w1.weight (4096x384 u8) | w1.weight_scale (4096x24 u8) | w2.weight (768x2048 u8) | w2.weight_scale (768x128 u8)
3342336 = 816 * 4096, so every record is page aligned (O_DIRECT friendly) and an
expert miss is a single pread. Source tensors are copied in checkpoint-file order
so the HDD reads sequentially. A JSON sidecar describes the layout and per-record
CRC32s (verified with --verify).

  repack_experts.py --out ~/nemochonk-engine/weights/experts.bin
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nemochonk.config import Config  # noqa: E402
from nemochonk.experts import PARTS  # noqa: E402
from nemochonk.st import SafeTensors  # noqa: E402

DEFAULT_MODEL = os.path.expanduser("~/storage/models/nemochonk-nano-95b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=os.path.expanduser("~/nemochonk-engine/weights/experts.bin"))
    ap.add_argument("--verify", action="store_true", help="re-check CRCs of an existing pack")
    args = ap.parse_args()
    cfg = Config.load(os.path.join(args.model, "params.json"))
    st = SafeTensors(args.model)
    moe = [(b.idx, b.mixer_sub) for b in cfg.moe_blocks]
    meta_path = args.out + ".json"

    rec_bytes = sum(st.infos[f"layers.{moe[0][1]}.experts.0.{p}"].nbytes for p in PARTS)

    if args.verify:
        meta = json.load(open(meta_path))
        assert meta["record_bytes"] == rec_bytes
        fd = os.open(args.out, os.O_RDONLY)
        bad = 0
        t0 = time.time()
        for r, crc in enumerate(meta["crc32"]):
            if zlib.crc32(os.pread(fd, rec_bytes, r * rec_bytes)) != crc:
                bad += 1
        print(f"verified {len(meta['crc32'])} records, {bad} bad, {time.time() - t0:.0f}s")
        sys.exit(1 if bad else 0)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_rec = len(moe) * cfg.n_experts
    part_off = [0]
    sub0 = moe[0][1]
    for p in PARTS[:-1]:
        part_off.append(part_off[-1] + st.infos[f"layers.{sub0}.experts.0.{p}"].nbytes)
    jobs = []  # (src shard, src offset, nbytes, dst offset, record)
    for i, (blk, sub) in enumerate(moe):
        for e in range(cfg.n_experts):
            r = i * cfg.n_experts + e
            for p, po in zip(PARTS, part_off):
                info = st.infos[f"layers.{sub}.experts.{e}.{p}"]
                jobs.append((info.shard, info.begin, info.nbytes, r * rec_bytes + po, r))
    jobs.sort(key=lambda j: (j[0], j[1]))  # sequential over the HDD
    out = os.open(args.out, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(out, n_rec * rec_bytes)
    t0, done, last = time.time(), 0, 0.0
    for shard, src, n, dst, _ in jobs:
        data = os.pread(st.fd(shard), n, src)
        os.pwrite(out, data, dst)
        os.posix_fadvise(st.fd(shard), src, n, os.POSIX_FADV_DONTNEED)
        done += n
        if time.time() - last > 15:
            last = time.time()
            rate = done / (last - t0) / 1e6
            print(f"  {done / 1e9:6.1f} / {n_rec * rec_bytes / 1e9:.1f} GB  {rate:.0f} MB/s",
                  flush=True)
    os.fsync(out)
    print(f"copied {done / 1e9:.1f} GB in {time.time() - t0:.0f}s; computing CRCs", flush=True)
    crcs = []
    for r in range(n_rec):
        rec = os.pread(out, rec_bytes, r * rec_bytes)
        crcs.append(zlib.crc32(rec))
        os.posix_fadvise(out, r * rec_bytes, rec_bytes, os.POSIX_FADV_DONTNEED)
    # spot-check against the source, record by record, for a sample
    for r in range(0, n_rec, 997):
        i, e = divmod(r, cfg.n_experts)
        src = b"".join(bytes(st.get(f"layers.{moe[i][1]}.experts.{e}.{p}").numpy().tobytes())
                       for p in PARTS)
        assert zlib.crc32(src) == crcs[r], f"record {r} mismatch"
    os.close(out)
    meta = {"format": "nemochonk-experts-v1", "record_bytes": rec_bytes,
            "parts": list(PARTS), "part_offsets": part_off,
            "moe_blocks": [b for b, _ in moe], "moe_sublayers": [s for _, s in moe],
            "n_experts": cfg.n_experts, "source": args.model, "crc32": crcs}
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    print(f"wrote {args.out} ({n_rec} records) and {meta_path}")


if __name__ == "__main__":
    main()
