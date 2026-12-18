"""Minimal zero-copy safetensors reader (mmap), written from scratch.

Only what the engine needs: parse the JSON header, mmap each shard once and
hand out tensors that alias the page cache. Nothing is read from disk until a
tensor's bytes are touched, so "loading" a 63 GB checkpoint costs nothing and
the OS page cache acts as the RAM tier of the expert store.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass

import numpy as np
import torch

_DTYPES = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "U8": (torch.uint8, 1),
    "I8": (torch.int8, 1),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}


@dataclass(frozen=True)
class TensorInfo:
    shard: str
    dtype: str
    shape: tuple[int, ...]
    begin: int  # absolute file offset
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


class SafeTensors:
    """All shards of a checkpoint behind one name -> tensor mapping."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "consolidated.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                shards = sorted(set(json.load(f)["weight_map"].values()))
        else:
            shards = sorted(
                f for f in os.listdir(model_dir) if f.endswith(".safetensors")
            )
        self.infos: dict[str, TensorInfo] = {}
        self._maps: dict[str, mmap.mmap] = {}
        self._fds: dict[str, int] = {}
        for shard in shards:
            path = os.path.join(model_dir, shard)
            with open(path, "rb") as f:
                (hlen,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(hlen))
            base = 8 + hlen
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                b, e = meta["data_offsets"]
                self.infos[name] = TensorInfo(
                    shard, meta["dtype"], tuple(meta["shape"]), base + b, base + e
                )

    def _map(self, shard: str) -> mmap.mmap:
        m = self._maps.get(shard)
        if m is None:
            path = os.path.join(self.model_dir, shard)
            fd = os.open(path, os.O_RDONLY)
            self._fds[shard] = fd
            m = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
            self._maps[shard] = m
        return m

    def fd(self, shard: str) -> int:
        self._map(shard)
        return self._fds[shard]

    def __contains__(self, name: str) -> bool:
        return name in self.infos

    def keys(self):
        return self.infos.keys()

    def get(self, name: str) -> torch.Tensor:
        """Zero-copy (read-only, page-cache backed) CPU tensor."""
        info = self.infos[name]
        tdtype, _ = _DTYPES[info.dtype]
        m = self._map(info.shard)
        arr = np.frombuffer(m, dtype=np.uint8, count=info.nbytes, offset=info.begin)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # read-only buffer warning
            t = torch.from_numpy(arr)
        return t.view(tdtype).reshape(info.shape)

    def read_into(self, name: str, out: torch.Tensor) -> None:
        """pread() a tensor's bytes into a preallocated (pinned) uint8 buffer."""
        info = self.infos[name]
        view = out.view(torch.uint8).reshape(-1).numpy()
        assert view.nbytes >= info.nbytes
        n = os.preadv(self.fd(info.shard), [memoryview(view)[: info.nbytes]], info.begin)
        assert n == info.nbytes, (name, n, info.nbytes)
