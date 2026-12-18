"""Test oracle: pure-PyTorch fallbacks copied verbatim (modulo imports) from Mistral's
vLLM fork (Apache-2.0, https://github.com/mistral/Mistral5-NemoChonk-Preview), files
vllm/models/mistral/mistral_large5/nvidia/{moe,wide_residual,gdp}.py,
vllm/model_executor/layers/layernorm.py and
vllm/model_executor/layers/fused_moe/flashinfer_moe_ep.py.

Used ONLY by tests to cross-check the engine's independent implementation.
"""

import torch
import torch.nn.functional as F
from einops import rearrange

_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


# --- moe.py --------------------------------------------------------------------
def sigmoid_bias_routing(gating_output, topk, *, router_biases, routed_scale, bias_space):
    logits = gating_output.float()
    scores = torch.sigmoid(logits)
    if router_biases is not None:
        bias = router_biases.float()
        keys = logits + bias if bias_space == "logit" else scores + bias
    else:
        keys = scores
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    return topk_weights, topk_ids


def clamped_relu2(input, clamp_scale):
    clamped = clamp_scale * torch.tanh(input.float() / clamp_scale)
    clamped = clamped.to(input.dtype)
    return torch.relu(clamped).square()


# --- wide_residual.py ----------------------------------------------------------
class WideResidualConnection:
    def __init__(self, num_residuals, max_forget, read_logit, write_logit, retention_logit):
        self.num_residuals = num_residuals
        self.max_forget = max_forget
        self.read_logit = read_logit
        self.write_logit = write_logit
        self.retention_logit = retention_logit

    def read(self, hidden_states):
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        factors = torch.sigmoid(self.read_logit.float())
        return torch.matmul(factors.to(residuals.dtype), residuals)

    def write(self, hidden_states, update):
        residuals = hidden_states.unflatten(-1, (self.num_residuals, -1))
        shape = (1,) * (residuals.ndim - 2) + (self.num_residuals, 1)
        write = 2 * torch.sigmoid(self.write_logit.float())
        write = write.to(residuals.dtype).view(shape)
        retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
        retention = retention.to(residuals.dtype).view(shape)
        return torch.addcmul(
            residuals * retention, update.to(residuals.dtype).unsqueeze(-2), write
        ).flatten(-2)


# --- layernorm.py RMSNormGated.forward_static -----------------------------------
def rms_norm_gated(x, weight, epsilon, z=None, group_size=None, norm_before_gate=True,
                   activation="silu"):
    orig_dtype = x.dtype
    x = x.float()
    weight = weight.float()
    z = z.float() if z is not None else z
    act_fn = F.sigmoid if activation == "sigmoid" else F.silu
    if z is not None and not norm_before_gate:
        x = x * act_fn(z)
    if group_size is None:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + epsilon)
        out = x_normed * weight
    else:
        x_group = rearrange(x, "... (g d) -> ... g d", d=group_size)
        variance = x_group.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_group * torch.rsqrt(variance + epsilon)
        out = rearrange(x_normed, "... g d -> ... (g d)") * weight
    if z is not None and norm_before_gate:
        out *= act_fn(z)
    return out.to(orig_dtype)


# --- gdp.py --------------------------------------------------------------------
def compute_log_decay(a_log, decay, dt_bias, lower_bound):
    log_decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias)
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


def _expand_householder_updates(q, k, v, g, beta):
    num_tokens, _, num_householder, _ = k.shape
    expanded_q = q.new_zeros(num_tokens, num_householder, *q.shape[1:])
    expanded_q[:, -1] = q
    expanded_g = g.new_zeros(num_tokens, num_householder, g.shape[1])
    expanded_g[:, 0] = g
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        expanded_g.flatten(0, 1).unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


def fla_fused_recurrent_reference(q, k, v, g, beta, scale, h0):
    """Line-by-line transcription of FLA's fused_recurrent_gated_delta_rule_fwd_kernel
    body (vllm/third_party/flash_linear_attention/ops/fused_recurrent.py L123-149),
    with use_qk_l2norm_in_kernel=True. Shapes: q,k [1,T,H,K], v [1,T,H,V], g,beta [1,T,H].
    """
    _, T, H, K = k.shape
    V = v.shape[-1]
    out = torch.zeros(1, T, H, V)
    h = h0.clone().float()  # [H, V, K]
    for hh in range(H):
        b_h = h[hh]
        for t in range(T):
            b_q = q[0, t, hh].float()
            b_k = k[0, t, hh].float()
            b_v = v[0, t, hh].float().clone()
            b_q = b_q / torch.sqrt(torch.sum(b_q * b_q) + 1e-6)
            b_k = b_k / torch.sqrt(torch.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            b_g = g[0, t, hh].float()
            b_h = b_h * torch.exp(b_g)
            b_v = b_v - torch.sum(b_h * b_k[None, :], 1)
            b_v = b_v * beta[0, t, hh].float()
            b_h = b_h + b_v[:, None] * b_k[None, :]
            out[0, t, hh] = torch.sum(b_h * b_q[None, :], 1)
        h[hh] = b_h
    return out, h


# --- flashinfer_moe_ep.py ------------------------------------------------------
def dequant_mxfp4_ue8m0_gran32(packed, scale):
    raw = packed.view(torch.uint8)
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=raw.device)
    values = torch.empty(raw.shape[0], raw.shape[1] * 2, dtype=torch.float32, device=raw.device)
    values[:, ::2] = lut[(raw & 0x0F).to(torch.int64)]
    values[:, 1::2] = lut[(raw >> 4).to(torch.int64)]
    decoded_scale = scale.view(torch.float8_e8m0fnu).float()
    return (values * decoded_scale.repeat_interleave(32, dim=-1)).to(torch.bfloat16)
