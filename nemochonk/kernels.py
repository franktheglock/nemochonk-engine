"""Triton kernels for gfx1030 (RDNA2): fused MXFP4 dequant + GEMV for routed experts.

RDNA2 has no FP4/FP8 hardware, so the kernel decodes E2M1 nibbles arithmetically and
applies the E8M0 block scale in registers. Packed weights are read once from the VRAM
expert slab, addressed by slot id, and never expanded to BF16 in memory.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _e2m1(c):
    """E2M1 code (int32, 0..15) -> float32 value."""
    e = (c >> 1) & 3
    m = (c & 1).to(tl.float32)
    mag = tl.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * tl.exp2((e - 1).to(tl.float32)))
    return tl.where((c & 8) != 0, -mag, mag)


@triton.jit
def _mxfp4_gemv_kernel(
    x_ptr, x_stride,           # [n, K] activations (fp32/bf16); stride 0 to broadcast
    w_ptr, s_ptr,              # slab [slots, R, K/2] u8, [slots, R, K/32] u8
    slot_ptr,                  # [n] int32 slot of each expert
    out_ptr,                   # [n, R] fp32
    R, K,
    BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_r = tl.program_id(1)
    slot = tl.load(slot_ptr + pid_e).to(tl.int64)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < R
    KH = K // 2
    w_base = w_ptr + slot * R * KH
    s_base = s_ptr + slot * R * (K // 32)
    x_base = x_ptr + pid_e * x_stride
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    HB: tl.constexpr = BLOCK_K // 2
    for k0 in range(0, KH, HB):
        cols = k0 + tl.arange(0, HB)  # packed byte index
        cmask = cols < KH
        m2 = rmask[:, None] & cmask[None, :]
        b = tl.load(w_base + rows[:, None] * KH + cols[None, :], mask=m2, other=0).to(tl.int32)
        sc = tl.load(s_base + rows[:, None] * (K // 32) + (cols[None, :] // 16), mask=m2, other=127)
        scale = tl.exp2(sc.to(tl.float32) - 127.0)
        xe = tl.load(x_base + 2 * cols, mask=cmask, other=0.0).to(tl.float32)
        xo = tl.load(x_base + 2 * cols + 1, mask=cmask, other=0.0).to(tl.float32)
        v = _e2m1(b & 15) * xe[None, :] + _e2m1(b >> 4) * xo[None, :]
        acc += tl.sum(v * scale, axis=1)
    tl.store(out_ptr + pid_e * R + rows, acc, mask=rmask)


def mxfp4_gemv(x: torch.Tensor, w_slab: torch.Tensor, s_slab: torch.Tensor,
               slots: torch.Tensor, broadcast_x: bool = False,
               block_r: int = 32, block_k: int = 256) -> torch.Tensor:
    """out[i] = W[slots[i]] @ x[i]  (or @ x[0] when broadcast_x). Returns fp32 [n, R]."""
    n = slots.shape[0]
    _, R, KH = w_slab.shape
    K = KH * 2
    x = x.contiguous()
    out = torch.empty(n, R, device=x.device, dtype=torch.float32)
    grid = (n, triton.cdiv(R, block_r))
    _mxfp4_gemv_kernel[grid](x, 0 if broadcast_x else x.stride(0), w_slab, s_slab, slots,
                             out, R, K, BLOCK_R=block_r, BLOCK_K=block_k)
    return out


@triton.jit
def _bf16_gemv_kernel(
    x_ptr, w_ptr, out_ptr, N, K,
    M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """out[m, n] = sum_k x[m, k] * W[n, k];  x fp32 [M, K], W bf16 [N, K], out fp32."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    for m in tl.static_range(M):
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cmask = cols < K
            w = tl.load(w_ptr + rows[:, None] * K + cols[None, :],
                        mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            x = tl.load(x_ptr + m * K + cols, mask=cmask, other=0.0)
            acc += tl.sum(w * x[None, :], axis=1)
        tl.store(out_ptr + m * N + rows, acc, mask=rmask)


def bf16_gemv(x: torch.Tensor, w: torch.Tensor, block_n: int = 16, block_k: int = 512) -> torch.Tensor:
    """x [M, K] (any float, used as fp32) @ w[N, K]^T (bf16) -> fp32 [M, N], for small M.

    rocBLAS BF16 GEMM/GEMV on gfx1030 runs at ~35 GB/s (no BF16 dot instructions);
    this kernel widens BF16 to FP32 in registers and is bandwidth bound.
    """
    M, K = x.shape
    N = w.shape[0]
    x = x.float().contiguous()
    out = torch.empty(M, N, device=x.device, dtype=torch.float32)
    _bf16_gemv_kernel[(triton.cdiv(N, block_n),)](x, w, out, N, K, M=M,
                                                  BLOCK_N=block_n, BLOCK_K=block_k)
    return out


@triton.jit
def _mxfp8_fake_quant_kernel(x_ptr, out_ptr, n_blocks, BLOCKS: tl.constexpr):
    """Dynamic MXFP8 (e4m3, block 32, E8M0 scale rounded up) quantize->dequantize."""
    pid = tl.program_id(0)
    b = pid * BLOCKS + tl.arange(0, BLOCKS)
    bmask = b < n_blocks
    offs = b[:, None] * 32 + tl.arange(0, 32)[None, :]
    y = tl.load(x_ptr + offs, mask=bmask[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(y), axis=1)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
    scale = (e8m0 << 23).to(tl.float32, bitcast=True)
    inv = tl.where(e8m0 == 0, 0.0, ((254 - e8m0) << 23).to(tl.float32, bitcast=True))
    q = tl.maximum(tl.minimum(y * inv[:, None], 448.0), -448.0)
    q = q.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(tl.float32)
    tl.store(out_ptr + offs, q * scale[:, None], mask=bmask[:, None])


def mxfp8_fake_quant(x: torch.Tensor) -> torch.Tensor:
    xc = x.float().contiguous()
    out = torch.empty_like(xc)
    nb = xc.numel() // 32
    _mxfp8_fake_quant_kernel[(triton.cdiv(nb, 64),)](xc, out, nb, BLOCKS=64)
    return out.to(x.dtype)


# ----------------------------------------------------------------------------- GDP decode
@triton.jit
def _gdp_decode_kernel(
    mixed_ptr, gate_ptr, db_ptr,            # [C] raw q|k|v, [H*V] gate, [H + H*NH] decay|beta logits
    conv_state_ptr, conv_w_ptr,             # [KC-1, C] fp32 (oldest first), [C, KC] fp32
    a_log_ptr, dt_bias_ptr, onorm_ptr,      # [H], [H], [H*V]
    S_ptr, out_ptr,                         # [H, V, K] fp32 (in place), [H*V] fp32
    C, eps,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NH: tl.constexpr, KC: tl.constexpr,
):
    """One decode step of Gated DeltaProduct for head program_id(0)."""
    h = tl.program_id(0)
    kk = tl.arange(0, K)
    vv = tl.arange(0, V)
    QD: tl.constexpr = H * K
    KD: tl.constexpr = H * NH * K

    # -- causal depthwise conv (kernel KC) over this head's channels + state roll, SiLU
    q_ch = h * K + kk
    q = tl.load(mixed_ptr + q_ch) * tl.load(conv_w_ptr + q_ch * KC + (KC - 1))
    for i in tl.static_range(KC - 1):
        q += tl.load(conv_state_ptr + i * C + q_ch) * tl.load(conv_w_ptr + q_ch * KC + i)
    q = q * tl.sigmoid(q)
    q = q / tl.sqrt(tl.sum(q * q) + 1e-6) * (1.0 / tl.sqrt(K * 1.0))

    a_log = tl.load(a_log_ptr + h).to(tl.float32)
    x = tl.load(db_ptr + h) + tl.load(dt_bias_ptr + h).to(tl.float32)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = -tl.exp(a_log) * softplus

    S = tl.load(S_ptr + h * V * K + vv[:, None] * K + kk[None, :])
    S = S * tl.exp(g)
    for j in tl.static_range(NH):
        k_ch = QD + h * NH * K + j * K + kk
        k = tl.load(mixed_ptr + k_ch) * tl.load(conv_w_ptr + k_ch * KC + (KC - 1))
        for i in tl.static_range(KC - 1):
            k += tl.load(conv_state_ptr + i * C + k_ch) * tl.load(conv_w_ptr + k_ch * KC + i)
        k = k * tl.sigmoid(k)
        k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
        v_ch = QD + KD + h * NH * V + j * V + vv
        v = tl.load(mixed_ptr + v_ch) * tl.load(conv_w_ptr + v_ch * KC + (KC - 1))
        for i in tl.static_range(KC - 1):
            v += tl.load(conv_state_ptr + i * C + v_ch) * tl.load(conv_w_ptr + v_ch * KC + i)
        v = v * tl.sigmoid(v)
        beta = tl.sigmoid(tl.load(db_ptr + H + h * NH + j))
        pred = tl.sum(S * k[None, :], axis=1)
        u = (v - pred) * beta
        S = S + u[:, None] * k[None, :]
        # roll this head's k / v conv state (only this program touches these channels)
        for i in tl.static_range(KC - 2):
            tl.store(conv_state_ptr + i * C + k_ch, tl.load(conv_state_ptr + (i + 1) * C + k_ch))
            tl.store(conv_state_ptr + i * C + v_ch, tl.load(conv_state_ptr + (i + 1) * C + v_ch))
        tl.store(conv_state_ptr + (KC - 2) * C + k_ch, tl.load(mixed_ptr + k_ch))
        tl.store(conv_state_ptr + (KC - 2) * C + v_ch, tl.load(mixed_ptr + v_ch))
    for i in tl.static_range(KC - 2):
        tl.store(conv_state_ptr + i * C + q_ch, tl.load(conv_state_ptr + (i + 1) * C + q_ch))
    tl.store(conv_state_ptr + (KC - 2) * C + q_ch, tl.load(mixed_ptr + q_ch))
    tl.store(S_ptr + h * V * K + vv[:, None] * K + kk[None, :], S)

    o = tl.sum(S * q[None, :], axis=1)  # [V]
    gt = tl.load(gate_ptr + h * V + vv)
    o = o * (gt * tl.sigmoid(gt))
    o = o / tl.sqrt(tl.sum(o * o) / V + eps)
    o = o * tl.load(onorm_ptr + h * V + vv).to(tl.float32)
    tl.store(out_ptr + h * V + vv, o)


def gdp_decode(mixed, gate, db, conv_state, conv_w, a_log, dt_bias, onorm, S, eps,
               H, K, V, NH):
    """Fused single-token GDP step. Updates conv_state and S in place; returns the
    gated-normed output [H*V] (input of wo)."""
    C = mixed.shape[-1]
    out = torch.empty(H * V, device=mixed.device, dtype=torch.float32)
    _gdp_decode_kernel[(H,)](mixed.reshape(-1).float().contiguous(),
                             gate.reshape(-1).float().contiguous(),
                             db.reshape(-1).float().contiguous(), conv_state, conv_w,
                             a_log, dt_bias, onorm, S, out, C, eps,
                             H=H, K=K, V=V, NH=NH, KC=conv_w.shape[1], num_warps=8)
    return out


# ----------------------------------------------------------------------------- wide residual
@triton.jit
def _wide_read_norm_kernel(s_ptr, logit_ptr, w_ptr, out_ptr, D, eps,
                           NS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    mix = tl.zeros([BLOCK], dtype=tl.float32)
    for s in tl.static_range(NS):
        f = tl.sigmoid(tl.load(logit_ptr + s))
        mix += f * tl.load(s_ptr + row * NS * D + s * D + cols, mask=m, other=0.0)
    var = tl.sum(mix * mix, axis=0) / D
    y = mix / tl.sqrt(var + eps) * tl.load(w_ptr + cols, mask=m, other=0.0)
    tl.store(out_ptr + row * D + cols, y, mask=m)


def wide_read_norm(streams, logit, w, eps):
    T, NS, D = streams.shape
    out = torch.empty(T, D, device=streams.device, dtype=torch.float32)
    _wide_read_norm_kernel[(T,)](streams, logit, w, out, D, eps, NS=NS,
                                 BLOCK=triton.next_power_of_2(D), num_warps=8)
    return out


@triton.jit
def _wide_write_kernel(s_ptr, u_ptr, wl_ptr, rl_ptr, D, max_forget,
                       NS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < D
    u = tl.load(u_ptr + row * D + cols, mask=m, other=0.0)
    for s in tl.static_range(NS):
        w = 2.0 * tl.sigmoid(tl.load(wl_ptr + s))
        r = 1.0 - max_forget * tl.sigmoid(-tl.load(rl_ptr + s))
        p = s_ptr + row * NS * D + s * D + cols
        tl.store(p, tl.load(p, mask=m, other=0.0) * r + u * w, mask=m)


def wide_write_(streams, update, write_logit, ret_logit, max_forget):
    """In-place streams_s = streams_s * retention_s + update * write_s."""
    T, NS, D = streams.shape
    _wide_write_kernel[(T,)](streams, update.float().contiguous(), write_logit, ret_logit,
                             D, max_forget, NS=NS, BLOCK=triton.next_power_of_2(D),
                             num_warps=8)
    return streams
