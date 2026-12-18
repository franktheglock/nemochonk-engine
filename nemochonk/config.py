"""Model configuration parsed directly from Mistral's params.json."""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BlockSpec:
    idx: int  # decoder block index (0..39)
    mixer: str  # "gdp" or "attn"
    ffn: str  # "none" | "dense" | "moe"
    mixer_sub: int  # sublayer index of the mixer in the checkpoint
    ffn_sub: int | None  # sublayer index of the FFN (dense) in the checkpoint


@dataclass
class Config:
    dim: int
    n_blocks: int
    vocab_size: int
    norm_eps: float
    # attention (DSA sparse MQA, NoPE)
    n_heads: int
    n_kv_heads: int
    head_dim: int
    dsa_topk: int
    # dense FFN
    hidden_dim: int
    relu2_clamp: float
    # GDP
    gdp_heads: int
    gdp_k_dim: int
    gdp_v_dim: int
    gdp_conv: int
    gdp_householder: int
    gdp_decay_lower_bound: float | None
    # MoE
    n_experts: int
    topk: int
    expert_hidden: int
    expert_latent: int
    routed_scale: float
    router_bias_space: str
    # wide residual
    n_streams: int
    max_forget: float
    blocks: list[BlockSpec] = field(default_factory=list)
    pattern: str = ""

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            p = json.load(f)
        gdp, moe, dsa = p["gdp"], p["moe"], p["dsa"]
        wr = p["residual"]["wide_residual"]
        assert p["nope"] == "nope" and p["ffn_type"] == "squared_relu"
        assert moe["renorm_strategy"] == "NORMALIZED_SIGMOID"
        assert moe["shortcut_moe_pos1"] and moe["expert_latent_rms_norm"]
        assert gdp["output_gate"] == "mamba2" and gdp["decay"]["activation"] == "softplus"
        pattern = p["hybrid_layer_pattern"]
        assert len(pattern) == p["n_layers"]
        blocks: list[BlockSpec] = []
        i = 0
        while i < len(pattern):
            c = pattern[i]
            assert c in "M*", (i, c)
            nxt = pattern[i + 1] if i + 1 < len(pattern) else ""
            ffn = {"-": "dense", "E": "moe"}.get(nxt, "none")
            blocks.append(
                BlockSpec(
                    idx=len(blocks),
                    mixer="gdp" if c == "M" else "attn",
                    ffn=ffn,
                    mixer_sub=i,
                    ffn_sub=i + 1 if ffn != "none" else None,
                )
            )
            i += 2 if ffn != "none" else 1
        return cls(
            dim=p["dim"],
            n_blocks=len(blocks),
            vocab_size=p["vocab_size"],
            norm_eps=p["norm_eps"],
            n_heads=p["n_heads"],
            n_kv_heads=p["n_kv_heads"],
            head_dim=p["head_dim"],
            dsa_topk=dsa["topk"],
            hidden_dim=p["hidden_dim"],
            relu2_clamp=float(p["squared_relu_tanh_clamp_scale"]),
            gdp_heads=gdp["n_qk_heads"],
            gdp_k_dim=gdp["qk_head_dim"],
            gdp_v_dim=gdp["v_head_dim"],
            gdp_conv=gdp["conv_kernel_size"],
            gdp_householder=gdp["num_householder"],
            gdp_decay_lower_bound=gdp["decay"]["lower_bound"],
            n_experts=moe["num_experts"],
            topk=moe["num_experts_per_tok"],
            expert_hidden=moe["expert_hidden_dim"],
            expert_latent=moe["expert_latent_dim"],
            routed_scale=float(moe["routed_scale"]),
            router_bias_space=moe["router_bias_space"],
            n_streams=wr["num_residuals"],
            max_forget=float(wr["retention"]["max_forget"]),
            blocks=blocks,
            pattern=pattern,
        )

    @property
    def moe_blocks(self) -> list[BlockSpec]:
        return [b for b in self.blocks if b.ffn == "moe"]
