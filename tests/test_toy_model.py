"""End-to-end smoke test on a tiny random checkpoint: CPU fp32 vs GPU (bf16 + fused
MXFP4 kernels + small VRAM expert cache that forces evictions), prefill + decode, and
consistency of incremental decode with a single full prefill."""

import os
import sys
import tempfile

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from make_toy import make  # noqa: E402
from nemochonk.config import Config  # noqa: E402
from nemochonk.model import NemoChonk, Numerics  # noqa: E402
from nemochonk.st import SafeTensors  # noqa: E402


@pytest.fixture(scope="module")
def toy():
    d = tempfile.mkdtemp(prefix="toy_nemochonk_")
    make(d)
    return Config.load(os.path.join(d, "params.json")), SafeTensors(d)


def build(cfg, st, device, numerics="bf16", slots=6):
    m = NemoChonk(cfg, st, device=device, numerics=Numerics(numerics), log=lambda s: None)
    if device == "cuda":
        m.init_expert_cache(slots)
    return m


def logits_seq(m, ids, split):
    """Prefill ids[:split], then decode the rest one at a time; return all logits."""
    s = m.new_state(64)
    outs = [m.forward(torch.tensor(ids[:split]), s, all_logits=True)]
    for t in ids[split:]:
        outs.append(m.forward(torch.tensor([t]), s, all_logits=True))
    return torch.cat([o.float().cpu() for o in outs])


def test_config_parse(toy):
    cfg, _ = toy
    assert [b.mixer for b in cfg.blocks] == ["gdp", "gdp", "attn", "gdp", "attn", "gdp", "gdp"]
    assert [b.ffn for b in cfg.blocks] == ["dense", "none", "moe", "moe", "moe", "moe", "dense"]


def test_cpu_incremental_equals_prefill(toy):
    cfg, st = toy
    m = build(cfg, st, "cpu")
    ids = [5, 17, 300, 42, 7, 1999, 88, 3]
    full = logits_seq(m, ids, len(ids))
    inc = logits_seq(m, ids, 3)
    assert torch.allclose(full, inc, atol=1e-3, rtol=1e-3), (full - inc).abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_gpu_matches_cpu_bf16(toy):
    cfg, st = toy
    ids = [5, 17, 300, 42, 7, 1999, 88, 3]
    c = logits_seq(build(cfg, st, "cpu", "bf16"), ids, 4)
    gm = build(cfg, st, "cuda", "bf16", slots=6)  # 6 slots < 16 experts: forces evictions
    g = logits_seq(gm, ids, 4)
    cos = torch.nn.functional.cosine_similarity(c, g, dim=-1)
    assert cos.min() > 0.999, cos
    assert gm.experts.stats.misses > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_gpu_matches_cpu_mxfp8(toy):
    """FP8 rounding flips amplify tiny bf16/fp32 differences, and the random toy
    model is chaotic, so require GPU-vs-CPU (mxfp8) to stay well inside the size of the
    quantization noise itself (CPU bf16 vs CPU mxfp8), not a fixed tolerance."""
    cfg, st = toy
    ids = [5, 17, 300, 42, 7, 1999, 88, 3]
    c_mx = logits_seq(build(cfg, st, "cpu", "mxfp8"), ids, 4)
    c_bf = logits_seq(build(cfg, st, "cpu", "bf16"), ids, 4)
    g_mx = logits_seq(build(cfg, st, "cuda", "mxfp8", slots=6), ids, 4)
    err_impl = (g_mx - c_mx).norm() / c_mx.norm()
    err_quant = (c_bf - c_mx).norm() / c_mx.norm()
    # Measured: 0.1% input noise moves this toy model's mxfp8 logits by ~27% (bf16: 0.4%),
    # so GPU-vs-CPU (~23%) is at the chaos floor. Bound it by the quantization noise.
    assert err_impl < 0.8 * err_quant, (err_impl, err_quant)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_host_tier_is_transparent(toy):
    """4 VRAM slots (= top-k) + 8 pinned host slots must equal 64 VRAM slots."""
    cfg, st = toy
    ids = [5, 17, 300, 42, 7, 1999, 88, 3, 11, 600]
    ref = build(cfg, st, "cuda", "bf16", slots=64)
    a = logits_seq(ref, ids, 4)
    m = NemoChonk(cfg, st, device="cuda", numerics=Numerics("bf16"), log=lambda s: None)
    m.init_expert_cache(4, host_slots=8)
    b = logits_seq(m, ids, 4)
    s = m.experts.stats
    assert s.host_hits > 0 and s.writebacks > 0 and s.disk_reads > 0, s.summary()
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_expert_pack_is_transparent(toy, tmp_path):
    """Experts served from a repack_experts.py pack must match the safetensors path."""
    import subprocess
    cfg, st = toy
    pack = str(tmp_path / "experts.bin")
    root = os.path.join(os.path.dirname(__file__), "..")
    subprocess.run([sys.executable, os.path.join(root, "repack_experts.py"),
                    "--model", st.model_dir, "--out", pack], check=True, capture_output=True)
    subprocess.run([sys.executable, os.path.join(root, "repack_experts.py"),
                    "--model", st.model_dir, "--out", pack, "--verify"], check=True,
                   capture_output=True)
    ids = [5, 17, 300, 42, 7, 1999, 88, 3]
    a = logits_seq(build(cfg, st, "cuda", "bf16", slots=6), ids, 4)
    m = NemoChonk(cfg, st, device="cuda", numerics=Numerics("bf16"), log=lambda s: None)
    m.init_expert_cache(6, host_slots=4, pack=pack)
    b = logits_seq(m, ids, 4)
    assert m.experts.stats.disk_reads > 0
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()
