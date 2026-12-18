"""From-scratch forward pass for Mistral 5 Nano (NemoChonk 95B-A7B), text path.

Semantics follow Mistral's reference vLLM fork (mistral_large5/nvidia/*), re-derived
and re-implemented here in plain PyTorch:

  streams  = embed(tok) repeated over 3 wide-residual streams
  per block (40 of them: 32 GDP + 8 DSA-attention mixers):
    x      = RMSNorm(read(streams, attn.read_logit))
    sc     = RMSNorm_sc(read(streams, shortcut.read_logit))        # MoE blocks only
    streams= attn_conn.write(streams, mixer(x))
    if ffn: y = RMSNorm(read(streams, ffn.read_logit))
            update = dense(y)  |  shared(y) + up(RMSNorm_lat(sum_k w_k expert_k(down(sc))))
            streams = ffn_conn.write(streams, update)
  logits = output(RMSNorm(read(streams, readout.read_logit)))      # fp32

read(s, l)  = sum_i sigmoid(l_i) * s_i
write(s, u) = s_i * (1 - max_forget*sigmoid(-r_i)) + 2*sigmoid(w_i) * u
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .config import BlockSpec, Config
from .experts import ExpertStore
from .numerics import (clamped_relu2, dequant_mxfp4, fake_quant_act_mxfp8,
                       fake_quant_weight_mxfp8, gated_group_rms_norm, l2norm,
                       rms_norm)
from .st import SafeTensors


@dataclass
class Numerics:
    """How faithfully to emulate the reference's low-precision serving path.

    bf16:  trunk linears use the BF16 master weights; activations unquantized.
    mxfp8: trunk linears that carry a `qscale_weight` use MXFP8-rounded weights and
           dynamically MXFP8-quantized inputs, and routed experts see MXFP8 inputs,
           as in vLLM ("MXFP4 x MXFP8") and in training (fake-quant at MXFP8).
    """
    mode: str = "mxfp8"

    @property
    def mx(self) -> bool:
        return self.mode == "mxfp8"


class Linear:
    """y = x W^T with W resident on the compute device."""

    def __init__(self, w: torch.Tensor, act_quant: bool, upcast: bool, fp32: bool = False):
        self.w = w
        self.act_quant = act_quant
        self.upcast = upcast  # CPU reference path: compute in fp32
        self.fp32 = fp32  # always fp32 math (router, decay/beta), also for prefill

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_quant:
            x = fake_quant_act_mxfp8(x)
        if self.upcast:
            return F.linear(x.float(), self.w.float())
        if self.w.dtype == torch.bfloat16 and x.shape[0] <= GEMV_MAX_M:
            return gemv(x, self.w)
        if self.fp32:
            return F.linear(x.float(), self.w.float())
        return F.linear(x.to(self.w.dtype), self.w).float()


GEMV_MAX_M = 8  # token counts up to this use the Triton BF16 GEMV (decode)


def gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from .kernels import bf16_gemv
    K = w.shape[1]
    if K >= 2048:
        return bf16_gemv(x, w, block_n=4, block_k=1024)
    return bf16_gemv(x, w, block_n=16, block_k=512)


@dataclass
class GDPState:
    conv: torch.Tensor  # [K-1, C] last raw conv inputs
    S: torch.Tensor  # [H, V, K] fp32 recurrent state


@dataclass
class AttnState:
    k: torch.Tensor  # [L, D]
    v: torch.Tensor  # [L, D]
    n: int = 0


@dataclass
class InferenceState:
    pos: int = 0
    blocks: list = field(default_factory=list)


@dataclass
class Timers:
    t: dict = field(default_factory=dict)

    def add(self, k, dt):
        self.t[k] = self.t.get(k, 0.0) + dt


def gdp_recurrence(q, k, v, g, beta, S):
    """Gated DeltaProduct over T tokens (exact sequential form).

    q [T,H,K], k [T,H,NH,K], v [T,H,NH,V] (post-conv), g [T,H] log-decay,
    beta [T,H,NH], S [H,V,K] fp32. Per token: S *= exp(g); then for each of the NH
    Householder steps j: S += beta_j (v_j - S k_j) k_j^T with k_j L2-normalized;
    finally o = S (q/|q|) * K^-0.5.  Returns (o [T,H,V], S).
    """
    T, H, K = q.shape
    NH = k.shape[2]
    q = l2norm(q.float()) * (K ** -0.5)
    k = l2norm(k.float())
    v = v.float()
    eg = torch.exp(g.float())
    outs = []
    for t in range(T):
        S = S * eg[t][:, None, None]
        for j in range(NH):
            kj = k[t, :, j]
            pred = torch.einsum("hvk,hk->hv", S, kj)
            u = (v[t, :, j] - pred) * beta[t, :, j, None]
            S = S + u[:, :, None] * kj[:, None, :]
        outs.append(torch.einsum("hvk,hk->hv", S, q[t]))
    return torch.stack(outs), S


class NemoChonk:
    def __init__(self, cfg: Config, st: SafeTensors, device="cuda", dtype=torch.bfloat16,
                 numerics: Numerics | None = None, expert_slots: int = 0,
                 n_blocks: int | None = None, log=print):
        self.cfg = cfg
        self.st = st
        self.device = torch.device(device)
        self.dtype = dtype
        self.num = numerics or Numerics()
        self.upcast = self.device.type == "cpu"
        self.n_blocks = n_blocks if n_blocks is not None else cfg.n_blocks
        self.log = log
        self.timers = Timers()
        self.sync = self.device.type == "cuda"
        self.trace = None  # optional dict collecting per-block activations
        self.route_log = None  # optional list collecting (block, ids) for profiling
        self.route_margins: list = []
        self.fused = True  # Triton MXFP4 GEMV for small token counts
        self.fused_max_tokens = 4
        self._load(expert_slots)

    # ------------------------------------------------------------------ load
    def _w(self, name: str, dtype=None, quant: bool = False) -> torch.Tensor:
        t = self.st.get(name)
        if self.upcast and dtype is None and not quant:
            return t  # CPU path: keep mmap'd bf16, upcast per matmul
        dev = t.to(self.device, dtype=dtype or self.dtype)
        if quant and self.num.mx:
            qs = name.removesuffix(".weight") + ".qscale_weight"
            if qs in self.st:
                dev = fake_quant_weight_mxfp8(dev, self.st.get(qs))
        return dev

    def _lin(self, *names: str, quant: bool = False, fp32: bool = False) -> Linear:
        ws = [self._w(n, quant=quant) for n in names]
        w = ws[0] if len(ws) == 1 else torch.cat(ws, 0)
        has_q = quant and self.num.mx and all(
            n.removesuffix(".weight") + ".qscale_weight" in self.st for n in names)
        return Linear(w, act_quant=has_q, upcast=self.upcast, fp32=fp32)

    def _vec(self, name: str) -> torch.Tensor:
        return self.st.get(name).to(self.device, dtype=torch.float32)

    def _load(self, expert_slots: int) -> None:
        cfg, t0 = self.cfg, time.perf_counter()
        self.blocks: list[dict] = []
        for spec in cfg.blocks[: self.n_blocks]:
            m = f"layers.{spec.mixer_sub}."
            b: dict = {"spec": spec}
            b["attn_norm"] = self._vec(m + "attention_norm.weight")
            b["attn_conn"] = self._conn(m + "attention_connection.")
            if spec.mixer == "gdp":
                a = m + "attention."
                b["wqkvg"] = self._lin(a + "wq.weight", a + "wk.weight", a + "wv.weight",
                                       a + "wo_gate.weight")
                # decay/beta logits: fp32 math on the bf16 weights (GEMV widens in-register)
                b["wdb"] = self._lin(a + "w_decay.weight", a + "w_beta.weight", fp32=True)
                b["conv"] = torch.cat([self._vec(a + "q_conv1d.weight"),
                                       self._vec(a + "k_conv1d.weight"),
                                       self._vec(a + "v_conv1d.weight")])  # [C, 4]
                b["A_log"] = self._vec(a + "decay.A_log")
                b["dt_bias"] = self._vec(a + "decay.dt_bias")
                b["o_norm"] = self._vec(a + "o_norm.weight")
                b["wo"] = self._lin(a + "wo.weight")
            else:
                a = m + "attention."
                b["wq"] = self._lin(a + "wq.weight", quant=True)
                b["wkv"] = self._lin(a + "wk.weight", a + "wv.weight", quant=True)
                b["wo"] = self._lin(a + "wo.weight", quant=True)
            if spec.ffn != "none":
                # dense FFN tensors live at their own sublayer; MoE tensors at the mixer's
                f = f"layers.{spec.ffn_sub}." if spec.ffn == "dense" else m
                b["ffn_norm"] = self._vec(f + "ffn_norm.weight")
                b["ffn_conn"] = self._conn(f + "ffn_connection.")
                if spec.ffn == "dense":
                    b["w1"] = self._lin(f + "ffn.ffn.w1.weight", quant=True)
                    b["w2"] = self._lin(f + "ffn.ffn.w2.weight", quant=True)
                else:
                    b["sc_norm"] = self._vec(f + "shortcut_moe_pre_norm.weight")
                    b["sc_read"] = self._vec(f + "shortcut_moe_reader.read_logit")
                    b["gate"] = self._lin(f + "gate.weight", fp32=True)  # fp32 math on bf16 weights
                    b["router_bias"] = self._vec(f + "router_biases")
                    b["down"] = self._lin(f + "routed_expert_down_proj.weight")
                    b["lat_norm"] = self._vec(f + "routed_expert_norm.weight")
                    b["up"] = self._lin(f + "routed_expert_up_proj.weight")
                    b["sw1"] = self._lin(f + "shared_experts.w1.weight", quant=True)
                    b["sw2"] = self._lin(f + "shared_experts.w2.weight", quant=True)
            self.blocks.append(b)
        self.readout = self._vec("wide_residual_readout.read_logit")
        self.norm = self._vec("norm.weight")
        self.emb = self.st.get("tok_embeddings.weight")  # stays mmap'd on host
        self.out_w = self.st.get("output.weight") if self.upcast else \
            self.st.get("output.weight").to(self.device)
        self.moe_subs = {b["spec"].idx: b["spec"].mixer_sub for b in self.blocks
                         if b["spec"].ffn == "moe"}
        self.experts = None
        if self.moe_subs and (self.upcast or expert_slots > 0):
            self.init_expert_cache(expert_slots)
        if self.sync:
            torch.cuda.synchronize()
        self.log(f"[load] resident weights ready in {time.perf_counter() - t0:.1f}s"
                 + (f", VRAM allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
                    if self.sync else ""))

    def init_expert_cache(self, n_slots: int, host_slots: int = 0, pack: str | None = None) -> None:
        """(Re)create the expert store: `n_slots` VRAM + `host_slots` pinned-RAM slots."""
        self.experts = None
        if self.sync:
            torch.cuda.empty_cache()
        self.experts = ExpertStore(self.st, self.moe_subs, self.device, n_slots=n_slots,
                                   n_experts=self.cfg.n_experts, host_slots=host_slots, pack=pack)

    def _conn(self, p: str) -> dict:
        c = {"read": self._vec(p + "reader.read_logit")}
        if p + "writer.write_logit" in self.st:
            c["write"] = self._vec(p + "writer.write_logit")
            c["ret"] = self._vec(p + "writer.discount.retention_logit")
        return c

    # ----------------------------------------------------------- state
    def new_state(self, max_len: int = 4096) -> InferenceState:
        cfg = self.cfg
        st = InferenceState()
        C = cfg.gdp_heads * (cfg.gdp_k_dim * (1 + cfg.gdp_householder)
                             + cfg.gdp_v_dim * cfg.gdp_householder)
        for b in self.blocks:
            if b["spec"].mixer == "gdp":
                st.blocks.append(GDPState(
                    conv=torch.zeros(cfg.gdp_conv - 1, C, device=self.device),
                    S=torch.zeros(cfg.gdp_heads, cfg.gdp_v_dim, cfg.gdp_k_dim,
                                  device=self.device)))
            else:
                kvd = torch.float32 if self.upcast else self.dtype
                st.blocks.append(AttnState(
                    k=torch.zeros(max_len, cfg.head_dim, device=self.device, dtype=kvd),
                    v=torch.zeros(max_len, cfg.head_dim, device=self.device, dtype=kvd)))
        return st

    # ----------------------------------------------------------- wide residual
    @staticmethod
    def _read(streams: torch.Tensor, logit: torch.Tensor) -> torch.Tensor:
        return torch.einsum("s,tsd->td", torch.sigmoid(logit), streams)

    def _read_norm(self, streams, logit, w):
        if not self.upcast and self.fused:
            from .kernels import wide_read_norm
            return wide_read_norm(streams, logit, w, self.cfg.norm_eps)
        return rms_norm(self._read(streams, logit), w, self.cfg.norm_eps)

    def _write(self, streams, conn, update):
        if not self.upcast and self.fused:
            from .kernels import wide_write_
            return wide_write_(streams, update, conn["write"], conn["ret"], self.cfg.max_forget)
        w = 2 * torch.sigmoid(conn["write"])
        r = 1 - self.cfg.max_forget * torch.sigmoid(-conn["ret"])
        return streams * r[None, :, None] + update.float()[:, None, :] * w[None, :, None]

    # ----------------------------------------------------------- mixers
    def _gdp(self, b, x, s: GDPState):
        cfg = self.cfg
        H, K, V, NH = cfg.gdp_heads, cfg.gdp_k_dim, cfg.gdp_v_dim, cfg.gdp_householder
        T = x.shape[0]
        qkvg = b["wqkvg"](x)
        qd, kd, vd = H * K, H * NH * K, H * NH * V
        mixed, gate = qkvg[:, : qd + kd + vd], qkvg[:, qd + kd + vd:]
        db = b["wdb"](x)
        if T == 1 and not self.upcast and self.fused:
            from .kernels import gdp_decode
            o = gdp_decode(mixed, gate, db, s.conv, b["conv"], b["A_log"], b["dt_bias"],
                           b["o_norm"], s.S, cfg.norm_eps, H, K, V, NH)
            return b["wo"](o[None])
        decay, beta_logits = db[:, :H], db[:, H:].view(T, H, NH)
        # causal depthwise conv (kernel 4) over raw q|k|v, then SiLU
        xin = torch.cat([s.conv, mixed.float()], 0)  # [K-1+T, C]
        w = b["conv"]
        Kc = w.shape[1]
        conv = sum(w[:, i] * xin[i: i + T] for i in range(Kc))
        s.conv = xin[-(Kc - 1):].clone()
        conv = F.silu(conv)
        q = conv[:, :qd].view(T, H, K)
        k = conv[:, qd: qd + kd].view(T, H, NH, K)
        v = conv[:, qd + kd:].view(T, H, NH, V)
        g = -torch.exp(b["A_log"]) * F.softplus(decay + b["dt_bias"])
        if cfg.gdp_decay_lower_bound is not None:
            g = g.clamp_min(cfg.gdp_decay_lower_bound)
        beta = torch.sigmoid(beta_logits)
        o, s.S = gdp_recurrence(q, k, v, g, beta, s.S)
        o = o.reshape(T, H * V)
        o = gated_group_rms_norm(o, gate, b["o_norm"], cfg.norm_eps, V)
        return b["wo"](o)

    def _attn(self, b, x, s: AttnState):
        cfg = self.cfg
        T = x.shape[0]
        D = cfg.head_dim
        q = b["wq"](x).view(T, cfg.n_heads, D)
        kv = b["wkv"](x)
        k, v = kv[:, :D], kv[:, D:]
        L0 = s.n
        if L0 + T > s.k.shape[0]:
            raise RuntimeError("KV cache full; increase max_len")
        s.k[L0: L0 + T] = k.to(s.k.dtype)
        s.v[L0: L0 + T] = v.to(s.v.dtype)
        s.n = L0 + T
        if s.n > cfg.dsa_topk and not getattr(self, "_warned_dsa", False):
            self.log(f"[warn] context {s.n} > DSA top-k {cfg.dsa_topk}: running dense "
                     "attention (indexer not implemented) - results are approximate")
            self._warned_dsa = True
        Kc, Vc = s.k[: s.n].float(), s.v[: s.n].float()
        scores = torch.einsum("thd,ld->htl", q.float(), Kc) * (D ** -0.5)
        qpos = torch.arange(L0, L0 + T, device=x.device)
        mask = torch.arange(s.n, device=x.device)[None, :] > qpos[:, None]
        scores = scores.masked_fill(mask[None], float("-inf"))
        p = torch.softmax(scores, -1)
        o = torch.einsum("htl,ld->thd", p, Vc).reshape(T, cfg.n_heads * D)
        return b["wo"](o)

    # ----------------------------------------------------------- FFNs
    def _relu2(self, x):
        return clamped_relu2(x, self.cfg.relu2_clamp,
                             torch.float32 if self.upcast else self.dtype)

    def _dense(self, b, y):
        return b["w2"](self._relu2(b["w1"](y)))

    def _route(self, b, sc):
        cfg = self.cfg
        logits = b["gate"](sc)  # fp32 [T, E]
        scores = torch.sigmoid(logits)
        if cfg.router_bias_space == "score":
            keys = scores + b["router_bias"]
        else:
            keys = logits + b["router_bias"]
        if self.route_log is not None:  # diagnostics: margin between k-th and (k+1)-th key
            top = torch.topk(keys, cfg.topk + 1, dim=-1).values
            self.route_margins.append((b["spec"].idx, (top[:, -2] - top[:, -1]).tolist()))
        ids = torch.topk(keys, cfg.topk, dim=-1).indices
        w = scores.gather(1, ids)
        w = w / w.sum(-1, keepdim=True) * cfg.routed_scale
        return ids, w

    def _experts(self, blk_idx, xl, ids, w):
        """sum_k w_k * W2_k relu2(W1_k x) for each token; xl [T, latent]."""
        if self.route_log is not None:
            self.route_log.append((blk_idx, ids.tolist()))
        if self.num.mx:
            xl = fake_quant_act_mxfp8(xl)
        if self.experts.on_device and self.fused and xl.shape[0] <= self.fused_max_tokens:
            return self._experts_fused(blk_idx, xl, ids, w)
        return self._experts_dequant(blk_idx, xl, ids, w)

    def _experts_fused(self, blk_idx, xl, ids, w):
        """Decode path: Triton fused MXFP4 GEMV straight from the VRAM slot slab."""
        from .kernels import mxfp4_gemv
        st = self.experts
        outs = []
        ids_l = ids.tolist()
        for t in range(xl.shape[0]):
            t0 = time.perf_counter()
            slots = torch.tensor(st.ensure(blk_idx, ids_l[t]), device=self.device,
                                 dtype=torch.int32)
            self.timers.add("expert_fetch", time.perf_counter() - t0)
            t0 = time.perf_counter()
            h = mxfp4_gemv(xl[t: t + 1].float(), st.slots[0], st.slots[1], slots,
                           broadcast_x=True)  # [k, hidden]
            h = self._relu2(h)
            if self.num.mx:
                h = fake_quant_act_mxfp8(h)
            y = mxfp4_gemv(h.float(), st.slots[2], st.slots[3], slots)  # [k, latent]
            outs.append((y * w[t, :, None]).sum(0))
            if self.sync:
                torch.cuda.synchronize()
            self.timers.add("expert_compute", time.perf_counter() - t0)
        return torch.stack(outs)

    def _experts_dequant(self, blk_idx, xl, ids, w):
        """Prefill / CPU path: dequantize each needed expert to dense, then matmul."""
        cfg = self.cfg
        T = xl.shape[0]
        out = torch.zeros(T, cfg.expert_latent, device=xl.device)
        cdt = torch.float32 if self.upcast else self.dtype
        uniq = torch.unique(ids).tolist()
        chunk = min(32, self.experts.n_slots) if self.experts.on_device else 32
        for c0 in range(0, len(uniq), chunk):
            sel = uniq[c0: c0 + chunk]
            t0 = time.perf_counter()
            (w1, s1, w2, s2), _ = self.experts.get(blk_idx, sel)
            if self.sync:
                torch.cuda.synchronize()
            self.timers.add("expert_fetch", time.perf_counter() - t0)
            t0 = time.perf_counter()
            W1 = dequant_mxfp4(w1, s1, cdt)  # [n, hidden, latent]
            W2 = dequant_mxfp4(w2, s2, cdt)  # [n, latent, hidden]
            for j, e in enumerate(sel):
                rows, which = (ids == e).nonzero(as_tuple=True)
                h = F.linear(xl[rows].to(cdt), W1[j])
                h = self._relu2(h)
                if self.num.mx:
                    h = fake_quant_act_mxfp8(h)
                y = F.linear(h.to(cdt), W2[j]).float()
                out.index_add_(0, rows, y * w[rows, which, None])
            if self.sync:
                torch.cuda.synchronize()
            self.timers.add("expert_compute", time.perf_counter() - t0)
        return out

    def _moe(self, b, y, sc):
        cfg = self.cfg
        ids, w = self._route(b, sc)
        xl = b["down"](sc)
        routed = self._experts(b["spec"].idx, xl, ids, w)
        routed = b["up"](rms_norm(routed, b["lat_norm"], cfg.norm_eps))
        shared = b["sw2"](self._relu2(b["sw1"](y)))
        return routed + shared

    # ----------------------------------------------------------- forward
    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.emb[tokens.cpu()].to(self.device, dtype=torch.float32)

    def forward(self, tokens: torch.Tensor, state: InferenceState,
                all_logits: bool = False) -> torch.Tensor:
        cfg = self.cfg
        x = self.embed(tokens)
        streams = x[:, None, :].repeat(1, cfg.n_streams, 1)  # [T, 3, D] fp32
        for b, s in zip(self.blocks, state.blocks):
            spec: BlockSpec = b["spec"]
            t0 = time.perf_counter()
            h = self._read_norm(streams, b["attn_conn"]["read"], b["attn_norm"])
            sc = None
            if spec.ffn == "moe":
                sc = self._read_norm(streams, b["sc_read"], b["sc_norm"])
            mix = self._gdp(b, h, s) if spec.mixer == "gdp" else self._attn(b, h, s)
            streams = self._write(streams, b["attn_conn"], mix)
            if self.sync:
                torch.cuda.synchronize()
            self.timers.add("mixer_" + spec.mixer, time.perf_counter() - t0)
            if spec.ffn != "none":
                t0 = time.perf_counter()
                y = self._read_norm(streams, b["ffn_conn"]["read"], b["ffn_norm"])
                upd = self._dense(b, y) if spec.ffn == "dense" else self._moe(b, y, sc)
                streams = self._write(streams, b["ffn_conn"], upd)
                if self.sync:
                    torch.cuda.synchronize()
                self.timers.add("ffn_" + spec.ffn, time.perf_counter() - t0)
            if self.trace is not None:
                self.trace[spec.idx] = streams.detach().float().cpu().clone()
        state.pos += tokens.shape[0]
        if self.n_blocks < cfg.n_blocks:
            return streams
        t0 = time.perf_counter()
        h = streams if all_logits else streams[-1:]
        h = self._read_norm(h.contiguous(), self.readout, self.norm)
        logits = self._head(h)
        if self.sync:
            torch.cuda.synchronize()
        self.timers.add("head", time.perf_counter() - t0)
        return logits

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        """fp32 logits (unemb_logits_in_fp32), chunked over the 262k vocab."""
        W = self.out_w
        if not self.upcast and h.shape[0] <= GEMV_MAX_M:
            return gemv(h, W)  # fp32 activations x bf16 weights, fp32 accumulate
        out = torch.empty(h.shape[0], W.shape[0], device=h.device)
        step = 32768
        for i in range(0, W.shape[0], step):
            out[:, i: i + step] = F.linear(h.float(), W[i: i + step].to(h.device).float())
        return out
