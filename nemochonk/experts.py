"""Routed-expert storage tiers: VRAM slots -> pinned host-RAM slots -> disk (mmap file).

Experts stay in their packed MXFP4 form (3.34 MB each: w1 [4096,384]u8 +
s1 [4096,24]u8 + w2 [768,2048]u8 + s2 [768,128]u8) in every tier; they are only
decoded inside the GEMV kernel (or transiently expanded for prefill).

Tiers are *exclusive*: an expert lives in VRAM or in host RAM, not both.
  * VRAM: fixed slot arrays addressed by slot id (the Triton kernel reads them in
    place). LRU. A VRAM victim is written back (D2H, ~0.3 ms) into the host tier.
  * Host: pinned slot arrays, LRU. Promoting to VRAM frees the host slot.
  * Disk: pread() of the safetensors ranges (parallel, thread pool), followed by
    POSIX_FADV_DONTNEED when a host tier exists, so the page cache does not keep a
    third copy. Without a host tier the page cache *is* the RAM tier.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch

from .st import SafeTensors

PARTS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
EXPERT_BYTES = 3342336


class ExpertStats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.vram_hits = 0
        self.host_hits = 0
        self.disk_reads = 0
        self.disk_bytes = 0
        self.disk_s = 0.0
        self.writebacks = 0

    @property
    def lookups(self):
        return self.vram_hits + self.host_hits + self.disk_reads

    @property
    def hits(self):
        return self.vram_hits

    @property
    def misses(self):
        return self.host_hits + self.disk_reads

    @property
    def hit_rate(self) -> float:
        return self.vram_hits / self.lookups if self.lookups else float("nan")

    def summary(self) -> dict:
        n = self.lookups or 1
        return {
            "lookups": self.lookups,
            "vram_hit_rate": round(self.vram_hits / n, 4),
            "host_hit_rate": round(self.host_hits / n, 4),
            "disk_rate": round(self.disk_reads / n, 4),
            "disk_reads": self.disk_reads,
            "disk_GB": round(self.disk_bytes / 1e9, 3),
            "disk_wall_s": round(self.disk_s, 3),
            "writebacks": self.writebacks,
        }


class ExpertStore:
    def __init__(self, st: SafeTensors, sub_of_block: dict[int, int], device,
                 n_slots: int = 0, n_experts: int = 512, host_slots: int = 0,
                 io_threads: int = 8, pin_host: bool = False, pack: str | None = None):
        self.st = st
        self.device = torch.device(device)
        self.sub_of_block = sub_of_block  # moe block idx -> checkpoint sublayer
        self.stats = ExpertStats()
        self.n_experts = n_experts
        sub0 = next(iter(sub_of_block.values()))
        self.shapes = [st.infos[self._name(sub0, 0, p)].shape for p in PARTS]
        self.bytes_per_expert = sum(int(torch.Size(s).numel()) for s in self.shapes)
        self.n_slots = n_slots
        self.host_slots = 0
        self.pack_fd = None
        if pack:
            import json
            meta = json.load(open(pack + ".json"))
            assert meta["record_bytes"] == self.bytes_per_expert
            self.pack_fd = os.open(pack, os.O_RDONLY)
            self.pack_index = {b: i for i, b in enumerate(meta["moe_blocks"])}
            self.pack_offsets = meta["part_offsets"]
            import numpy as np
            self.pack_map = np.memmap(pack, dtype=np.uint8, mode="r")
            assert meta["moe_sublayers"] == [sub_of_block[b] for b in meta["moe_blocks"]]
        self.on_device = self.device.type != "cpu"
        if not self.on_device:
            return
        assert n_slots > 0
        self.slots = [torch.empty((n_slots, *s), dtype=torch.uint8, device=self.device)
                      for s in self.shapes]
        self.lru: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.free = list(range(n_slots))
        self.host_slots = host_slots
        if host_slots:
            # pageable by default: H2D/D2H measured 9-11 GB/s vs 12 GB/s pinned, without
            # the amdgpu SVM pinning stall seen when pinning >10 GB on this box
            self.host = [torch.empty((host_slots, *s), dtype=torch.uint8) for s in self.shapes]
            if pin_host:
                self.host = [h.pin_memory() for h in self.host]
        self.hlru: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.hfree = list(range(host_slots))
        self.n_stage = 16
        self.stage = [[torch.empty(s, dtype=torch.uint8).pin_memory() for s in self.shapes]
                      for _ in range(self.n_stage)]
        self.pool = ThreadPoolExecutor(io_threads)
        self.copy_stream = torch.cuda.Stream(self.device)

    @staticmethod
    def _name(sub: int, e: int, part: str) -> str:
        return f"layers.{sub}.experts.{e}.{part}"

    def host_tensors(self, block: int, e: int) -> list[torch.Tensor]:
        if self.pack_fd is not None:
            base = (self.pack_index[block] * self.n_experts + e) * self.bytes_per_expert
            out = []
            for off, shp in zip(self.pack_offsets, self.shapes):
                n = int(torch.Size(shp).numel())
                arr = self.pack_map[base + off: base + off + n]
                out.append(torch.from_numpy(arr.copy()).reshape(shp))
            return out
        sub = self.sub_of_block[block]
        return [self.st.get(self._name(sub, e, p)) for p in PARTS]

    def _pread(self, block: int, e: int, buf: list[torch.Tensor]) -> None:
        if self.pack_fd is not None:  # one contiguous record on fast storage
            off = (self.pack_index[block] * self.n_experts + e) * self.bytes_per_expert
            views = [memoryview(b.numpy()).cast("B") for b in buf]
            n = os.preadv(self.pack_fd, views, off)
            assert n == self.bytes_per_expert, (block, e, n)
            if self.host_slots:
                os.posix_fadvise(self.pack_fd, off, n, os.POSIX_FADV_DONTNEED)
            return
        sub = self.sub_of_block[block]
        for p, b in zip(PARTS, buf):
            name = self._name(sub, e, p)
            self.st.read_into(name, b)
            if self.host_slots:
                info = self.st.infos[name]
                os.posix_fadvise(self.st.fd(info.shard), info.begin, info.nbytes,
                                 os.POSIX_FADV_DONTNEED)

    def _host_put(self, key, vslot: int) -> None:
        """Write a VRAM victim back into the host tier (async D2H on copy_stream)."""
        if not self.host_slots:
            return
        if self.hfree:
            h = self.hfree.pop()
        else:
            _, h = self.hlru.popitem(last=False)
        for dst, src in zip(self.host, self.slots):
            dst[h].copy_(src[vslot], non_blocking=True)
        self.hlru[key] = h
        self.stats.writebacks += 1

    def ensure(self, block: int, ids: list[int]) -> list[int]:
        """Make experts resident in VRAM; return their slot indices (same order)."""
        cur = torch.cuda.current_stream(self.device)
        out: list = [None] * len(ids)
        need = []
        for i, e in enumerate(ids):
            s = self.lru.get((block, e))
            if s is not None:
                self.lru.move_to_end((block, e))
                self.stats.vram_hits += 1
                out[i] = s
            else:
                need.append(i)
        if not need:
            return out
        protect = {(block, e) for e in ids}
        if len(protect) > self.n_slots:
            raise ValueError(f"{len(protect)} experts requested at once but only "
                             f"{self.n_slots} VRAM slots")
        self.copy_stream.wait_stream(cur)  # kernels still reading victim slots finish first
        disk: list[tuple[int, int]] = []  # (position in ids, vram slot)
        with torch.cuda.stream(self.copy_stream):
            for i in need:
                key = (block, ids[i])
                if self.free:
                    s = self.free.pop()
                else:
                    victim, s = self.lru.popitem(last=False)
                    while victim in protect:
                        self.lru[victim] = s
                        victim, s = self.lru.popitem(last=False)
                    self._host_put(victim, s)
                h = self.hlru.pop(key, None)
                if h is not None:
                    for dst, src in zip(self.slots, self.host):
                        dst[s].copy_(src[h], non_blocking=True)
                    self.hfree.append(h)
                    self.stats.host_hits += 1
                else:
                    disk.append((i, s))
                self.lru[key] = s
                out[i] = s
        if disk:
            t0 = time.perf_counter()
            for c0 in range(0, len(disk), self.n_stage):
                chunk = disk[c0: c0 + self.n_stage]
                self.copy_stream.synchronize()  # staging buffers are free again
                futs = [self.pool.submit(self._pread, block, ids[i], self.stage[j])
                        for j, (i, _) in enumerate(chunk)]
                for f in futs:
                    f.result()
                with torch.cuda.stream(self.copy_stream):
                    for j, (_, s) in enumerate(chunk):
                        for dst, b in zip(self.slots, self.stage[j]):
                            dst[s].copy_(b, non_blocking=True)
            self.stats.disk_reads += len(disk)
            self.stats.disk_bytes += len(disk) * self.bytes_per_expert
            self.stats.disk_s += time.perf_counter() - t0
        cur.wait_stream(self.copy_stream)
        return out

    def get(self, block: int, ids: list[int]) -> tuple[list[torch.Tensor], list[int] | None]:
        """Packed [n, ...] tensors for experts `ids` (in that order)."""
        if not self.on_device:
            parts = [self.host_tensors(block, e) for e in ids]
            self.stats.disk_reads += len(ids)
            return [torch.stack([p[i] for p in parts]) for i in range(4)], None
        slots = self.ensure(block, ids)
        idx = torch.tensor(slots, device=self.device)
        return [t.index_select(0, idx) for t in self.slots], slots

    @property
    def capacity(self) -> int:
        return self.n_slots + self.host_slots

    def warm(self, keys: list[tuple[int, int]]) -> int:
        """Preload (block, expert) pairs, hottest first, up to VRAM+host capacity.

        Loads in checkpoint order per block (friendlier to an HDD); since the store
        is LRU, the hottest keys are touched last so they end up in VRAM.
        """
        keys = list(keys)[: self.capacity]
        by_block: dict[int, list[int]] = {}
        for b, e in keys:
            by_block.setdefault(b, []).append(e)
        for b in sorted(by_block):
            es = sorted(by_block[b])
            for c0 in range(0, len(es), self.n_stage):
                self.ensure(b, es[c0: c0 + self.n_stage])
        hottest = keys[: self.n_slots]
        for b, e in reversed(hottest):
            self.ensure(b, [e])
        return len(keys)
