"""Numeric building blocks: MXFP4 decode, MXFP8 fake-quant, norms, activation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# OCP E2M1 code -> value. Code bit 3 is the sign.
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

_LUT2: dict[tuple, torch.Tensor] = {}


def _byte_lut(device, dtype) -> torch.Tensor:
    """[256, 2] table: byte -> (value of low nibble, value of high nibble).

    MXFP4 packing (verified against vLLM's `_dequant_mxfp4_ue8m0_gran32`):
    element 2i is the LOW nibble of byte i, element 2i+1 the HIGH nibble.
    """
    key = (str(device), dtype)
    t = _LUT2.get(key)
    if t is None:
        lut = torch.tensor(E2M1, dtype=torch.float32)
        b = torch.arange(256)
        t = torch.stack([lut[b & 0xF], lut[b >> 4]], dim=-1).to(device=device, dtype=dtype)
        _LUT2[key] = t
    return t


def e8m0_to_float(s: torch.Tensor) -> torch.Tensor:
    """UE8M0 exponent byte -> 2**(e-127) as float32 (exact via bit construction)."""
    return (s.to(torch.int32) << 23).view(torch.float32)


def dequant_mxfp4(packed: torch.Tensor, scales: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """packed [..., R, C/2] uint8 + scales [..., R, C/32] uint8 -> [..., R, C].

    Block size 32 along the input (last) dim; each block shares one E8M0 scale.
    """
    *lead, R, Ch = packed.shape
    C = Ch * 2
    vals = _byte_lut(packed.device, dtype)[packed.long()]  # [..., R, C/2, 2]
    vals = vals.reshape(*lead, R, C // 32, 32)
    sc = e8m0_to_float(scales).to(dtype).unsqueeze(-1)  # power of two: exact in bf16
    return (vals * sc).reshape(*lead, R, C)


def fake_quant_weight_mxfp8(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """BF16 weight + FP32 power-of-two block scale [out, in/32] -> MXFP8-rounded weight.

    Mirrors vLLM's `quantize_weight_to_mxfp8` (scale, clamp to +-448, cast e4m3),
    then dequantizes, so the result is what vLLM's MXFP8 GEMM multiplies by.
    """
    out_dim, in_dim = w.shape
    m, n = scale.shape
    bm, bn = out_dim // m, in_dim // n
    s = scale.float().to(w.device).view(m, 1, n, 1)
    x = w.float().view(m, bm, n, bn) / s
    q = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s).reshape(out_dim, in_dim).to(w.dtype)


def fake_quant_act_mxfp8(x: torch.Tensor) -> torch.Tensor:
    """Dynamic MXFP8 activation quantization along the last dim (blocks of 32).

    Same scale rule as the reference Triton kernel `_rms_norm_store`: the E8M0
    scale is amax/448 rounded *up* to a power of two.
    """
    if x.is_cuda:
        from .kernels import mxfp8_fake_quant  # bit-identical single-kernel version
        return mxfp8_fake_quant(x)
    shape = x.shape
    y = x.float().reshape(*shape[:-1], shape[-1] // 32, 32)
    amax = y.abs().amax(-1, keepdim=True)
    bits = (amax / 448.0).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e = torch.clamp(exp + round_up.to(torch.int32), max=254)
    scale = e8m0_to_float(e)
    inv = torch.where(e == 0, torch.zeros_like(scale), e8m0_to_float(254 - e))
    q = (y * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(shape).to(x.dtype)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf * w.float()


def gated_group_rms_norm(x, gate, w, eps, group):
    """RMSNormGated(norm_before_gate=False, silu): norm(x * silu(gate)) per group."""
    x = x.float() * F.silu(gate.float())
    xs = x.unflatten(-1, (-1, group))
    xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)
    return xs.flatten(-2) * w.float()


def clamped_relu2(x: torch.Tensor, clamp: float, dtype=torch.bfloat16) -> torch.Tensor:
    """relu(c * tanh(x / c))**2 with the reference's rounding point (cast before relu)."""
    c = (clamp * torch.tanh(x.float() / clamp)).to(dtype)
    return torch.relu(c).square()


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)
