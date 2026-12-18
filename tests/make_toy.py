"""Write a tiny random checkpoint with the real tensor naming/layout, for smoke tests."""

import json
import os
import sys

import torch
from safetensors.torch import save_file


def make(out_dir: str, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    D, H, HD, FF = 128, 2, 32, 256
    GH, GK, GV, NH = 2, 32, 16, 3
    E, TOPK, EH, EL = 16, 4, 64, 32
    V = 2048
    pattern = "M-M*EME*EMEM-"
    params = {
        "dim": D, "n_layers": len(pattern), "head_dim": HD, "hidden_dim": FF, "n_heads": H,
        "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": V, "nope": "nope",
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128},
        "moe": {"num_experts": E, "num_experts_per_tok": TOPK, "routed_scale": 3.16,
                "expert_hidden_dim": EH, "num_shared_experts": 1, "expert_latent_dim": EL,
                "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
                "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
        "hybrid_layer_pattern": pattern, "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {"n_qk_heads": GH, "n_v_heads": GH, "qk_head_dim": GK, "v_head_dim": GV,
                "conv_kernel_size": 4, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": NH},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    }

    def r(*s, scale=None):
        t = torch.randn(*s, generator=g)
        if scale is None:
            scale = s[-1] ** -0.5 if len(s) > 1 else 0.5
        return (t * scale).to(torch.bfloat16)

    def qs(out, inp):  # power-of-two block scales like the checkpoint
        return torch.full((out, inp // 32), 2.0 ** -9)

    T = {}
    T["tok_embeddings.weight"] = r(V, D, scale=1.0)
    T["output.weight"] = r(V, D)
    T["norm.weight"] = (1 + r(D, scale=0.1).float()).bfloat16()
    T["wide_residual_readout.read_logit"] = r(3)
    i = 0
    while i < len(pattern):
        c, nxt = pattern[i], (pattern[i + 1] if i + 1 < len(pattern) else "")
        p = f"layers.{i}."
        T[p + "attention_norm.weight"] = (1 + r(D, scale=0.1).float()).bfloat16()
        for k in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            T[p + "attention_connection." + k] = r(3)
        a = p + "attention."
        if c == "M":
            T[a + "wq.weight"] = r(GH * GK, D)
            T[a + "wk.weight"] = r(GH * NH * GK, D)
            T[a + "wv.weight"] = r(GH * NH * GV, D)
            T[a + "wo_gate.weight"] = r(GH * GV, D)
            T[a + "w_decay.weight"] = r(GH, D)
            T[a + "w_beta.weight"] = r(GH * NH, D)
            T[a + "q_conv1d.weight"] = r(GH * GK, 4, scale=0.5)
            T[a + "k_conv1d.weight"] = r(GH * NH * GK, 4, scale=0.5)
            T[a + "v_conv1d.weight"] = r(GH * NH * GV, 4, scale=0.5)
            T[a + "decay.A_log"] = r(GH)
            T[a + "decay.dt_bias"] = r(GH)
            T[a + "o_norm.weight"] = (1 + r(GH * GV, scale=0.1).float()).bfloat16()
            T[a + "wo.weight"] = r(D, GH * GV)
        else:
            for n, (o, ii) in {"wq": (H * HD, D), "wk": (HD, D), "wv": (HD, D),
                               "wo": (D, H * HD)}.items():
                T[a + n + ".weight"] = r(o, ii)
                T[a + n + ".qscale_weight"] = qs(o, ii)
        if nxt in "-E" and nxt:
            f = f"layers.{i + 1}." if nxt == "-" else p
            T[f + "ffn_norm.weight"] = (1 + r(D, scale=0.1).float()).bfloat16()
            for k in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
                T[f + "ffn_connection." + k] = r(3)
            if nxt == "-":
                T[f + "ffn.ffn.w1.weight"] = r(FF, D)
                T[f + "ffn.ffn.w1.qscale_weight"] = qs(FF, D)
                T[f + "ffn.ffn.w2.weight"] = r(D, FF)
                T[f + "ffn.ffn.w2.qscale_weight"] = qs(D, FF)
            else:
                T[f + "shortcut_moe_pre_norm.weight"] = (1 + r(D, scale=0.1).float()).bfloat16()
                T[f + "shortcut_moe_reader.read_logit"] = r(3)
                T[f + "gate.weight"] = r(E, D)
                T[f + "router_biases"] = torch.randn(E, generator=g) * 0.01
                T[f + "routed_expert_down_proj.weight"] = r(EL, D)
                T[f + "routed_expert_norm.weight"] = (1 + r(EL, scale=0.1).float()).bfloat16()
                T[f + "routed_expert_up_proj.weight"] = r(D, EL)
                T[f + "shared_experts.w1.weight"] = r(EH, D)
                T[f + "shared_experts.w1.qscale_weight"] = qs(EH, D)
                T[f + "shared_experts.w2.weight"] = r(D, EH)
                T[f + "shared_experts.w2.qscale_weight"] = qs(D, EH)
                for e in range(E):
                    x = f + f"experts.{e}."
                    T[x + "w1.weight"] = torch.randint(0, 256, (EH, EL // 2), generator=g, dtype=torch.uint8)
                    T[x + "w1.weight_scale"] = torch.randint(122, 126, (EH, EL // 32), generator=g, dtype=torch.uint8)
                    T[x + "w2.weight"] = torch.randint(0, 256, (EL, EH // 2), generator=g, dtype=torch.uint8)
                    T[x + "w2.weight_scale"] = torch.randint(122, 126, (EL, EH // 32), generator=g, dtype=torch.uint8)
        i += 2 if nxt in ("-", "E") and nxt else 1
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(T)
    half = len(names) // 2
    shards = {"consolidated-00001-of-00002.safetensors": names[:half],
              "consolidated-00002-of-00002.safetensors": names[half:]}
    wm = {}
    for fn, ns in shards.items():
        save_file({n: T[n].contiguous() for n in ns}, os.path.join(out_dir, fn))
        wm.update({n: fn for n in ns})
    with open(os.path.join(out_dir, "consolidated.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    with open(os.path.join(out_dir, "params.json"), "w") as f:
        json.dump(params, f)


if __name__ == "__main__":
    make(sys.argv[1])
