"""Tekken (v15) tokenizer: byte-level BPE over `tekken.json`, ids offset by specials.

The BPE merge loop is delegated to `tiktoken` (a generic BPE engine); vocabulary,
pre-tokenization regex and special-token layout come straight from tekken.json.
"""

from __future__ import annotations

import base64
import json

import tiktoken


class Tekken:
    def __init__(self, path: str):
        with open(path) as f:
            t = json.load(f)
        cfg = t["config"]
        self.n_special = cfg["default_num_special_tokens"]
        n_vocab = cfg["default_vocab_size"] - self.n_special
        ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in t["vocab"][:n_vocab]}
        self.specials = {s["token_str"]: s["rank"] for s in t["special_tokens"]}
        self.id_to_special = {v: k for k, v in self.specials.items()}
        self.enc = tiktoken.Encoding(name="tekken", pat_str=cfg["pattern"],
                                     mergeable_ranks=ranks, special_tokens={})
        self.bos = self.specials["<s>"]
        self.eos = self.specials["</s>"]

    def encode(self, text: str, bos: bool = True) -> list[int]:
        ids = [i + self.n_special for i in self.enc.encode(text)]
        return ([self.bos] if bos else []) + ids

    def special(self, name: str) -> int:
        return self.specials[name]

    def decode_bytes(self, ids: list[int]) -> bytes:
        out = []
        for i in ids:
            if i < self.n_special:
                out.append(self.id_to_special.get(i, f"<{i}>").encode())
            else:
                out.append(self.enc.decode_single_token_bytes(i - self.n_special))
        return b"".join(out)

    def decode(self, ids: list[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def chat(self, user: str, system: str | None = None, reasoning: str | None = "high") -> list[int]:
        """Instruct format, assembled from the special tokens (see NOTES.md)."""
        ids = [self.bos]
        if system:
            ids += [self.special("[SYSTEM_PROMPT]")] + self.encode(system, False) + \
                   [self.special("[/SYSTEM_PROMPT]")]
        if reasoning:
            ids += [self.special("[MODEL_SETTINGS]")] + \
                   self.encode(json.dumps({"reasoning_effort": reasoning}), False) + \
                   [self.special("[/MODEL_SETTINGS]")]
        ids += [self.special("[INST]")] + self.encode(user, False) + [self.special("[/INST]")]
        return ids
