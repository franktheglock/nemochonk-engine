"""Cross-check engine components against the reference implementation's math.

Run: .venv/bin/python -m pytest -q tests/test_components.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import oracle_vllm as ref  # noqa: E402
from nemochonk import numerics as nx  # noqa: E402
from nemochonk.model import gdp_recurrence  # noqa: E402

torch.manual_seed(0)


def test_mxfp4_dequant_matches_reference():
    packed = torch.randint(0, 256, (64, 384), dtype=torch.uint8)
    scales = torch.randint(110, 135, (64, 24), dtype=torch.uint8)
    a = nx.dequant_mxfp4(packed, scales, torch.bfloat16)
    b = ref.dequant_mxfp4_ue8m0_gran32(packed, scales)
    assert torch.equal(a, b)


def test_routing_matches_reference():
    logits = torch.randn(7, 512) * 3
    bias = torch.randn(512) * 0.1
    w_ref, ids_ref = ref.sigmoid_bias_routing(logits, 10, router_biases=bias,
                                              routed_scale=3.16, bias_space="score")
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + bias, 10, dim=-1).indices
    w = scores.gather(1, ids)
    w = w / w.sum(-1, keepdim=True) * 3.16
    assert torch.equal(ids.int(), ids_ref)
    assert torch.allclose(w, w_ref)


def test_clamped_relu2():
    x = torch.randn(1000, dtype=torch.bfloat16) * 20
    assert torch.equal(nx.clamped_relu2(x, 16.0, torch.bfloat16), ref.clamped_relu2(x, 16.0))


def test_wide_residual_read_write():
    S, D, T = 3, 64, 5
    rl, wl, rt = torch.randn(S), torch.randn(S), torch.randn(S)
    conn = ref.WideResidualConnection(S, 0.1, rl, wl, rt)
    streams = torch.randn(T, S, D)
    upd = torch.randn(T, D)
    # engine formulas (model.py _read/_write)
    read = torch.einsum("s,tsd->td", torch.sigmoid(rl), streams)
    w = 2 * torch.sigmoid(wl)
    r = 1 - 0.1 * torch.sigmoid(-rt)
    wrote = streams * r[None, :, None] + upd[:, None, :] * w[None, :, None]
    assert torch.allclose(read, conn.read(streams.flatten(1)), atol=1e-6)
    assert torch.allclose(wrote.flatten(1), conn.write(streams.flatten(1), upd), atol=1e-6)


def test_gated_rmsnorm():
    x, z, w = torch.randn(4, 1536), torch.randn(4, 1536), torch.randn(1536)
    a = nx.gated_group_rms_norm(x, z, w, 1e-5, 64)
    b = ref.rms_norm_gated(x, w, 1e-5, z=z, group_size=64, norm_before_gate=False)
    assert torch.allclose(a, b, atol=1e-5)


def test_gdp_matches_fla_householder_expansion():
    """Engine's GDP recurrence vs. vLLM's expansion of each token into NH steps fed
    to (a transcription of) FLA's fused recurrent gated-delta-rule kernel."""
    T, H, NH, K, V = 6, 3, 3, 128, 64
    q = torch.randn(T, H, K)
    k = torch.randn(T, H, NH, K)
    v = torch.randn(T, H, NH, V)
    a_log, dt_bias = torch.randn(H) * 0.5, torch.randn(H)
    g = ref.compute_log_decay(a_log, torch.randn(T, H), dt_bias, None)
    beta = torch.sigmoid(torch.randn(T, H, NH))
    S0 = torch.randn(H, V, K) * 0.1
    o, S = gdp_recurrence(q, k, v, g, beta, S0.clone())
    eq, ek, ev, eg, eb = ref._expand_householder_updates(q, k, v, g, beta)
    ro, rS = ref.fla_fused_recurrent_reference(eq, ek, ev, eg, eb, K ** -0.5, S0)
    ro = ro[0].unflatten(0, (-1, NH))[:, -1]  # output of each token's last step
    assert torch.allclose(o, ro, atol=1e-4), (o - ro).abs().max()
    assert torch.allclose(S, rS, atol=1e-4)


def test_mxfp8_act_quant_properties():
    x = torch.randn(3, 768) * 5
    q = nx.fake_quant_act_mxfp8(x)
    rel = ((q - x).abs() / x.abs().clamp_min(1e-3)).median()
    assert rel < 0.07  # e4m3: 3 mantissa bits
    # idempotent: re-quantizing a quantized tensor is exact
    assert torch.equal(nx.fake_quant_act_mxfp8(q), q)
