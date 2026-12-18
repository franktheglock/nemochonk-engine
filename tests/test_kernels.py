"""GPU kernel tests: fused MXFP4 GEMV vs dequant + matmul. Needs a GPU."""
import os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nemochonk.numerics import dequant_mxfp4  # noqa: E402
from nemochonk.kernels import mxfp4_gemv  # noqa: E402


def _case(R, K, n=10, slots=40):
    g = torch.Generator().manual_seed(R + K)
    w = torch.randint(0, 256, (slots, R, K // 2), dtype=torch.uint8, generator=g).cuda()
    s = torch.randint(118, 130, (slots, R, K // 32), dtype=torch.uint8, generator=g).cuda()
    sl = torch.randperm(slots, generator=g)[:n].int().cuda()
    x = torch.randn(n, K, generator=g).cuda()
    out = mxfp4_gemv(x, w, s, sl)
    W = dequant_mxfp4(w[sl.long()], s[sl.long()], torch.float32)
    ref = torch.einsum("nrk,nk->nr", W, x)
    err = ((out - ref).abs().max() / ref.abs().max()).item()
    assert err < 1e-4, err
    xb = torch.randn(1, K, generator=g).cuda()
    outb = mxfp4_gemv(xb, w, s, sl, broadcast_x=True)
    refb = torch.einsum("nrk,k->nr", W, xb[0])
    assert ((outb - refb).abs().max() / refb.abs().max()).item() < 1e-4
    return w, s, sl, x


def test_w1_shape():
    _case(4096, 768)


def test_w2_shape():
    _case(768, 4096)


if __name__ == "__main__":
    for R, K in [(4096, 768), (768, 4096)]:
        w, s, sl, x = _case(R, K)
        for br, bk in [(16, 256), (32, 256), (64, 128), (32, 512), (64, 256), (16, 512), (128, 128)]:
            for _ in range(3):
                mxfp4_gemv(x, w, s, sl, block_r=br, block_k=bk)
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(50):
                mxfp4_gemv(x, w, s, sl, block_r=br, block_k=bk)
            torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 50
            gb = w[0].numel() * 10 * 1.0625 / 1e9
            print(f"R={R} K={K} BR={br} BK={bk}: {dt*1e6:.0f} us/10 experts, {gb/dt:.0f} GB/s packed")


def test_gdp_decode_kernel_matches_torch():
    import torch.nn.functional as F
    from nemochonk.kernels import gdp_decode
    from nemochonk.model import gdp_recurrence
    from nemochonk.numerics import gated_group_rms_norm
    torch.manual_seed(0)
    H, K, V, NH, KC = 24, 128, 64, 3, 4
    C = H * K + H * NH * K + H * NH * V
    mixed = torch.randn(1, C, device="cuda")
    gate = torch.randn(1, H * V, device="cuda")
    db = torch.randn(1, H + H * NH, device="cuda")
    conv_state = torch.randn(KC - 1, C, device="cuda")
    conv_w = torch.randn(C, KC, device="cuda") * 0.5
    a_log, dt_bias = torch.randn(H, device="cuda") * 0.5, torch.randn(H, device="cuda")
    onorm = torch.randn(H * V, device="cuda")
    S = torch.randn(H, V, K, device="cuda") * 0.1
    # torch reference (same steps as NemoChonk._gdp)
    xin = torch.cat([conv_state, mixed], 0)
    conv = F.silu(sum(conv_w[:, i] * xin[i: i + 1] for i in range(KC)))
    q = conv[:, :H * K].view(1, H, K)
    k = conv[:, H * K: H * K + H * NH * K].view(1, H, NH, K)
    v = conv[:, H * K + H * NH * K:].view(1, H, NH, V)
    g = -torch.exp(a_log) * F.softplus(db[:, :H] + dt_bias)
    beta = torch.sigmoid(db[:, H:].view(1, H, NH))
    o, S_ref = gdp_recurrence(q, k, v, g, beta, S.clone())
    ref = gated_group_rms_norm(o.reshape(1, H * V), gate, onorm, 1e-5, V)[0]
    state_ref = xin[-(KC - 1):].clone()
    cs, S2 = conv_state.clone(), S.clone()
    out = gdp_decode(mixed, gate, db, cs, conv_w, a_log, dt_bias, onorm, S2, 1e-5, H, K, V, NH)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-3), (out - ref).abs().max()
    assert torch.allclose(S2, S_ref, atol=1e-5), (S2 - S_ref).abs().max()
    assert torch.equal(cs, state_ref)


def test_wide_residual_kernels():
    from nemochonk.kernels import wide_read_norm, wide_write_
    from nemochonk.numerics import rms_norm
    s = torch.randn(3, 3, 3072, device="cuda")
    rl, wl, tl_ = (torch.randn(3, device="cuda") for _ in range(3))
    w = torch.randn(3072, device="cuda")
    ref = rms_norm(torch.einsum("s,tsd->td", torch.sigmoid(rl), s), w, 1e-5)
    assert torch.allclose(wide_read_norm(s, rl, w, 1e-5), ref, atol=1e-4, rtol=1e-4)
    u = torch.randn(3, 3072, device="cuda")
    ref = s * (1 - 0.1 * torch.sigmoid(-tl_))[None, :, None] + u[:, None] * (2 * torch.sigmoid(wl))[None, :, None]
    assert torch.allclose(wide_write_(s.clone(), u, wl, tl_, 0.1), ref, atol=1e-5)
