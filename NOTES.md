# NemoChonk-Nano-95B-A7B-Preview: architecture notes and engine log

Sources, in order of authority:
1. `params.json` and the safetensors headers of `mistralai/NemoChonk-Nano-95B-A7B-Preview`
   (revision `9cd610c3`).
2. Mistral's reference vLLM fork, `github.com/mistral/Mistral5-NemoChonk-Preview` (commit
   `16916ca`). The checkpoint is detected as `MistralLarge5ForCausalLM`, implemented in
   `vllm/models/mistral/mistral_large5/nvidia/` (`model.py`, `gdp.py`, `moe.py`,
   `wide_residual.py`, `sparse_mqa.py`, `indexer.py`, `mlp.py`), with the config
   translation in `vllm/transformers_utils/configs/mistral.py::_remap_mistral_large5_args`.
3. The model card. It says little about the architecture; where it disagrees with the
   brief, the checkpoint wins.

## Corrections to the brief

| Brief said | Actual (verified from params.json + checkpoint) |
|---|---|
| "32 linear + 12 attention of 44+ layers" | **72 sublayers = 40 decoder blocks: 32 GDP (linear-attention) + 8 full/sparse attention** |
| GDP/Mamba-style linear attention | **Gated DeltaProduct** (gated delta rule with 3 Householder updates per token), Mamba2-style gated output norm, causal conv 4 |
| Full attention | **DSA sparse MQA**: 16 query heads, **1 KV head**, head_dim 256, **NoPE (no positional encoding at all)**, top-2048 keys chosen by a lightning indexer |
| "512 experts, 10 routed + 1 shared" | Correct, but it is a **latent shortcut MoE**: routed experts run in a 768-d latent space (down-projection 3072→768, experts 768→4096→768, RMSNorm, up-projection 768→3072). The router and down-projection read the block's *input* (the "shortcut"), the shared expert reads the post-mixer stream |
| Weights ship MXFP4 | Only the **routed experts** are MXFP4 (47.9 GB). The trunk is **BF16 master weights** (9.9 GB incl. embeddings), with **FP32 MXFP8 block scales** (`qscale_weight`) for the attention projections, dense FFNs and shared experts |
| Residual stream | **3-stream "wide residual"** with learned sigmoid read/write/retention gates per sublayer |

## Dimensions

| | value |
|---|---|
| hidden `dim` | 3072 |
| decoder blocks | 40 (from 72 sublayers) |
| vocab | 262,144 (Tekken v15: 1,000 special + 261,144 BPE) |
| norm | RMSNorm, eps 1e-5, `y = x * rsqrt(mean(x^2)+eps) * w` (no +1) |
| embeddings | untied; `tok_embeddings` [262144, 3072], `output` [262144, 3072]; logits in fp32 |
| max context | 1,048,576 (model card) |

### Block layout (`hybrid_layer_pattern`)

`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`

One character per sublayer. `M` = GDP mixer, `*` = attention mixer, `-` = dense FFN,
`E` = MoE FFN. An FFN belongs to the mixer before it. Parsed into blocks:

```
blk  0 M-   1 M-   2 M    3 *E   4 ME   5 ME   6 M    7 *E   8 ME   9 ME
blk 10 ME  11 M   12 *E  13 ME  14 ME  15 ME  16 M   17 *E  18 ME  19 ME
blk 20 ME  21 M   22 *E  23 ME  24 ME  25 ME  26 M   27 *E  28 ME  29 ME
blk 30 ME  31 M   32 *E  33 ME  34 ME  35 M   36 *E  37 ME  38 M-  39 M-
```
FFNs: 28 MoE, 4 dense (blocks 0, 1, 38, 39), 8 none.

**Checkpoint naming quirk:** tensors are named by *sublayer* index. A dense FFN sits at
its own sublayer (`layers.1.ffn.ffn.w1`), but the MoE tensors of an `E` sublayer are stored
under the **mixer's** sublayer index (`layers.5.experts.*`, `layers.5.gate`,
`layers.5.ffn_norm` for the `*E` at sublayers 5–6).

### Wide residual (3 streams), `wide_residual.py`

```
streams_s = embed(tok)                       for s = 0..2     (init: copy)
read(l)   = sum_s sigmoid(l_s) * streams_s                 (no normalization of the gates)
write(u)  : streams_s = streams_s * (1 - 0.1*sigmoid(-r_s)) + 2*sigmoid(w_s) * u
final     = RMSNorm(read(wide_residual_readout.read_logit)) -> output head (fp32)
```
Each sublayer has its own `{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` (3 values each, BF16).
`max_forget = 0.1`.

### Block forward (`MistralLarge5DecoderLayer.forward`)

```
x  = RMSNorm_attn(read(attn_conn))                       # mixer input
sc = RMSNorm_shortcut(read(shortcut_moe_reader))         # MoE blocks: read BEFORE the mixer writes
streams = attn_conn.write(mixer(x))
if ffn:
    y = RMSNorm_ffn(read(ffn_conn))
    update = dense(y)                                    # '-' blocks
           | shared(y) + up(RMSNorm_lat(routed(down(sc), route(sc))))   # 'E' blocks
    streams = ffn_conn.write(update)
```

### GDP: Gated DeltaProduct linear attention (32 blocks), `gdp.py`

| param | value |
|---|---|
| heads (qk = v) | 24 |
| key head dim | 128 |
| value head dim | 64 |
| Householder updates per token | 3 |
| conv kernel | 4 (causal depthwise, no bias, SiLU) |
| state per layer | S [24, 64, 128] fp32 + conv window [3, 16896] |

Projections (all BF16, no MXFP8 scales): `wq` [3072,3072], `wk` [9216,3072] (= 24×3×128),
`wv` [4608,3072] (= 24×3×64), `wo_gate` [1536,3072], `w_decay` [24,3072],
`w_beta` [72,3072], `wo` [3072,1536], `decay.A_log` [24], `decay.dt_bias` [24],
`o_norm` [1536].

```
q|k|v = SiLU(causal_conv1d(x @ [wq;wk;wv]^T))      # q [24,128], k [24,3,128], v [24,3,64]
g     = -exp(A_log) * softplus(x @ w_decay^T + dt_bias)    # log decay per head
beta  = sigmoid(x @ w_beta^T)                        # [24,3]
per token:  S <- S * exp(g)
            for j in 0..2:  k_j <- k_j/|k_j|;  S <- S + beta_j (v_j - S k_j) k_j^T
            o = S (q/|q|) * 128^-0.5
out = wo( RMSNorm_group64( o * SiLU(x @ wo_gate^T) ) * o_norm )
```
vLLM implements this by expanding every token into 3 gated-delta-rule steps (decay only
on the first, q only on the last) and calling FLA's `chunk_gated_delta_rule` /
`fused_recurrent_gated_delta_rule` with `use_qk_l2norm_in_kernel=True`, default scale
`K^-0.5`, l2norm eps 1e-6 (`x / sqrt(sum x^2 + 1e-6)`).

### Attention: DSA sparse MQA (8 blocks), `sparse_mqa.py`, `indexer.py`

- `wq` [4096,3072] (16 heads × 256), `wk` [256,3072], `wv` [256,3072], `wo` [3072,4096].
  All four carry MXFP8 `qscale_weight`.
- **NoPE**: no RoPE, no QK-norm. Softmax scale `256^-0.5`, causal.
- Each query attends only to the **top-2048** previous tokens chosen by a per-layer
  "lightning indexer" (`indexer.wq_b` [512,3072] = 4 heads × 128, `indexer.wk` [128,3072],
  `weights_proj` [4,3072], LayerNorms `q_input_norm`, `k_norm` with bias; FP8 in serving).
  `dsa.sharing` gives every one of the 8 attention layers its own indexer (`full`).
- **When context ≤ 2048, top-2048 selects every causal key, so sparse attention equals
  dense causal attention exactly.** The engine runs dense attention and logs a warning
  past 2048 tokens. The indexer is not implemented yet.
- Serving uses an FP8 KV cache (`fp8_kv_cache: true`); the engine keeps K/V in BF16.

### Dense FFN (4 blocks) and shared expert

Non-gated MLP with a **tanh-clamped squared ReLU**:
`w2( relu(16·tanh(w1 x / 16))^2 )` (the tanh output is cast to BF16 before relu, as in
the reference). Dense: `w1` [12288,3072], `w2` [3072,12288]. Shared expert:
`w1` [4096,3072], `w2` [3072,4096]. All carry MXFP8 scales.

### Latent shortcut MoE (28 blocks), `moe.py`

```
logits = sc @ gate^T   (fp32, [512])
scores = sigmoid(logits)
ids    = top10(scores + router_biases)                 # bias in score space, selection only
w      = scores[ids] / sum(scores[ids]) * 3.16         # routed_scale
z      = sc @ routed_expert_down_proj^T                # [768]
r      = sum_k w_k * W2_k relu2clamp(W1_k z)           # W1_k [4096,768], W2_k [768,4096]
routed = routed_expert_up_proj( RMSNorm_768(r) )       # [3072]
```
Per expert per token: 6.29M MACs. Per token: 280 expert evaluations, 1.76 G MACs.

### MXFP4 expert format (`converted.PackMxfp4RoutedExperts`)

Per expert, per layer: `w1.weight` U8 [4096,384], `w1.weight_scale` U8 [4096,24],
`w2.weight` U8 [768,2048], `w2.weight_scale` U8 [768,128]. **3,342,336 bytes per expert.**

- Standard OCP MX: **block size 32 along the input dim**, one **E8M0** scale byte per
  block (`2^(e-127)`), values are **E2M1** `{0,.5,1,1.5,2,3,4,6}` with sign in bit 3.
- **Packing: element 2i = low nibble of byte i, element 2i+1 = high nibble** (verified
  against vLLM's `_dequant_mxfp4_ue8m0_gran32`; a test asserts bit-exact equality).
- Layout is plain row-major `[out, in/2]`: no swizzle in the checkpoint (vLLM swizzles at
  load time for its kernels).
- vLLM serves the experts as MXFP4 weights × MXFP8 activations.

### Trunk quantization (`quantization` block)

`qformat_weight: fp8_e4m3`, `BLOCK` 1×32, `use_ue8m0_for_qscales`, dynamic FP8
activations. The checkpoint stores the BF16 master weight plus an FP32 power-of-two scale
`[out, in/32]`. vLLM requantizes to MXFP8 at load. The model was trained at MXFP8
(model card), so this fake-quant *is* the training-time forward.
The engine offers `--numerics mxfp8` (default, mirrors vLLM: MXFP8-rounded weights,
MXFP8-quantized activations into those linears and into the experts) and
`--numerics bf16` (master weights, unquantized activations).

### Tokenizer (`tekken.json`, v15)

- Byte-level BPE, 261,144 merges by rank; token id = rank + 1000.
- Pre-tokenizer regex is in `config.pattern`.
- Specials: `<unk>`=0, `<s>`=1, `</s>`=2, `[INST]`=3, `[/INST]`=4, `[SYSTEM_PROMPT]`=17,
  `[/SYSTEM_PROMPT]`=18, `[THINK]`=34, `[/THINK]`=35, `[MODEL_SETTINGS]`=36,
  `[/MODEL_SETTINGS]`=37, `[IMG]`=10, `[IMG_BREAK]`=12, `[IMG_END]`=13.
- Chat format (verified token-exact against `mistral_common` 1.13.1):
  `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST]`.
  `mistral_common` always emits the settings block, defaulting to `"high"`.

### Not used by the text engine

- **MTP head** (`mtp_*`, 1.9 GB): 1 extra MoE+attention layer for 3-token speculative
  decoding.
- **Vision encoder** (Pixtral-style, 30 layers, 3.3 GB).

### Weight budget

| part | bytes |
|---|---|
| routed experts (MXFP4) | 47.92 GB |
| GDP projections (BF16) | 3.95 GB |
| MoE router / latent proj / shared experts (BF16) | 1.76 GB |
| attention (BF16) | 0.46 GB |
| dense FFN (BF16) | 0.60 GB |
| output head (BF16) | 1.61 GB |
| embeddings (BF16) | 1.61 GB |
| MTP + vision (unused) | 5.22 GB |

Resident on GPU: 8.39 GB (everything except embeddings, experts, MTP, vision).

## Validation (how we know the output is right)

No reference implementation of this model runs on this machine. vLLM's kernels need
CUDA/FP4 hardware, and llama.cpp does not support the architecture. Validation is therefore layered:

1. **Component oracles** (`tests/test_components.py`, `tests/oracle_vllm.py`). Each piece
   is checked against code transcribed verbatim from the reference fork's pure-PyTorch
   fallbacks: MXFP4 dequant, MXFP8 fake-quant (bit-exact), the GDP recurrence (against a
   transcription of the FLA recurrent kernel), the wide residual, the router, and the
   clamped relu².
2. **Kernel tests** (`tests/test_kernels.py`). The Triton MXFP4 GEMV, GDP decode step and
   wide-residual read/write match the torch path.
3. **Toy checkpoint end to end** (`tests/test_toy_model.py`). This is a random checkpoint
   with the real tensor naming and a mixed hybrid pattern. The tests cover: incremental
   decode equals full prefill; GPU equals CPU in bf16; GPU vs CPU in mxfp8, where the
   implementation error must be under 0.8× the quantization error; and the host tier and
   NVMe pack being transparent. **17/17 pass.**
4. **Real weights, GPU fast path vs CPU fp32 path** (`validate.py`, `logs/validate_bf16.*`).
   The setup is a 13-token prompt plus 2 forced decode tokens. Two independent
   implementations are compared: CPU fp32 with the dequant path, and GPU bf16 with the
   Triton kernels.
   - Final logits cos **0.99990**; top-1 agreement **100%**; identical top-5.
   - Decode-step relative error at the last block is ~1.5%.
   - Prefill reaches 12% at the last block, concentrated on two tokens. The cause is
     **router near-ties**: 68 of 420 token×block top-10 sets differ between bf16 and fp32.
     At every flip the fp32 score margin between the 10th and 11th expert is 0–0.034,
     against a median margin of 0.0051 over all routings. This is a
     precision-sensitivity effect of top-k routing, not a semantic bug.
5. **Tokenizer** is token-exact against `mistral_common` 1.13.1, chat template included.
6. **Teacher-forced perplexity on real weights** (`run.py ppl`, `logs/ppl_*.json`):

   | text | tokens | ppl mxfp8 | ppl bf16 | top-1 acc |
   |---|---|---|---|---|
   | Dickens, *A Tale of Two Cities* opening (memorized) | 104 | 1.320 | 1.321 | 96.1% |
   | fresh prose written for this test (unseen) | 111 | 10.30 | 10.27 | 45–46% |
   | Python code | 104 | 1.689 | 1.701 | 89.3% |

   Memorized text gets near-1 perplexity. Novel prose is in the range expected from a
   strong LM on 111 tokens. MXFP8 activation fake-quant (the checkpoint's intended
   numerics) and plain bf16 agree to within 0.3%.
7. **Generation**:
   - Greedy completion: "The capital of France is Paris. It is the largest city in France and one of…"
   - Chat with reasoning (`logs/chat_sky.log`): asked to explain in three sentences why
     the sky is blue, the model writes a coherent `[THINK]` plan, then gives a correct
     three-sentence Rayleigh-scattering answer.
   - Printing-press continuation (64-token bench): factual and fluent.

## Measured results (V620, NVMe expert pack, mxfp8 numerics)

All numbers are measured unless marked. "Warm" means the expert store was preloaded from
`weights/profile_bench.json` (5,089 experts seen in an earlier run) and the remainder
streamed from NVMe on demand. Timer breakdowns come from a synchronizing run, so they
add up to slightly more than the free-running wall time.

| run | prompt | gen | TTFT | decode tok/s | VRAM hit (decode) | peak RSS | peak VRAM |
|---|---|---|---|---|---|---|---|
| first light: HDD safetensors, cold, naive | 6 | 16 | 114.8 s | 0.13 | n/a | | |
| NVMe pack, cold, before kernels | 64 | 64 | 15.5 s | 2.14 | 47.5% (+17.9% host) | 11.25 GiB | 30.21 GiB |
| NVMe pack, warm, torch path | 64 | 64 | | 2.40 | | | |
| + Triton bf16 GEMV | 64 | 64 | 10.9 s | 4.41 | | | |
| **final, warm** (`logs/bench_final_64.json`) | 64 | 64 | **10.9 s** | **8.70** | 96.8% | 11.27 GiB | 30.21 GiB |
| **final, warm, long** (`logs/bench_final_512.json`) | 512 | 256 | **20.8 s** | **11.75** | 99.5% | 12.42 GiB | 30.26 GiB |
| chat, realistic text (`logs/chat_sky.log`) | 25 | 200 | 10.3 s | **7.39** | 95.5% (3.5% disk) | | |
| `profile_decode.py`, fully warm, no sync | 12 | 64 | | ~10 | ~97% | | |

- The 512-token prompt is a repeated paragraph, so its 99.5% hit rate is a best case.
  Expect **7–9 tok/s** on varied text, where 3–4% of expert lookups go to NVMe at
  ~0.6 ms each.
- Expert store: 6,846 VRAM slots (22.9 GB, 47.8% of all 14,336 experts) and 2,570 pageable
  host slots (8.6 GB), each with LRU and exclusive tiers. The other ~35% live only on NVMe.
- Prefill is ~25 tok/s at 512 tokens. Of 20.8 s: GDP 8.4 s (token-sequential torch
  recurrence, not chunked), expert compute 8.4 s (dequant to bf16 + GEMM), fetch 3.2 s
  (1,800 cold experts, 6 GB).
- Synchronized decode breakdown per token, from the 512/256 run:
  - MoE 55 ms in total: expert fetch/LRU bookkeeping 10 ms plus MXFP4 GEMV 16 ms; the rest
    is routing, the latent down/up projections and the shared expert.
  - GDP 15 ms, attention 8 ms, head 3.3 ms, dense 2.4 ms.
- Profiler (warm, no sync): the GPU is busy only ~39 ms of a ~100 ms token. The bf16
  GEMVs take 19 ms (~500 GB/s effective), mxfp4_gemv 8.5 ms (~100 GB/s, poor) and
  H2D copies ~4 ms. **The remaining ~60 ms is CPU-side**: ~670 kernel launches per
  token, plus one host sync per MoE layer to read the routing ids back.

### Optimization log

| change | decode tok/s |
|---|---|
| HDD safetensors, cold | 0.13 |
| expert repack onto NVMe (one page-aligned 3.34 MB record per expert, `repack_experts.py`) | 2.14 |
| warm-profile preload | 2.40 |
| Triton bf16 GEMV for every M≤8 matmul (rocBLAS bf16 runs at ~35 GB/s on gfx1030) | 4.41 |
| fused MXFP8 act-quant kernel, router and decay/beta via GEMV, fused GDP decode kernel, fused wide-residual read+norm and write | ~8.7–11.7 |

### What is not implemented or untested

- **DSA lightning indexer.** Attention is dense. That is exact up to 2,048 tokens of
  context; past that the engine warns and keeps attending densely. This differs from the
  reference, which then attends only to the top-2048 keys. Contexts over 2,048 tokens are
  untested.
- MTP head (speculative decoding) and the vision encoder are not loaded.
- No batching (one sequence at a time).
- The longest generation tested is 256 tokens and the longest context 768 tokens.
- MXFP8 numerics are emulated as fake-quant in bf16/fp32. The reference runs real FP8 GEMMs
  on Blackwell, so results are close but not bit-identical.

### Next optimization steps, ranked by expected gain per effort

1. **Cut CPU launch overhead** (~60% of decode wall time). Capture the per-block decode in
   HIP graphs: routing ids need to stay on the GPU, so the slot lookup has to move to a
   device-side table. Alternatively, fuse more of each block into a few Triton kernels.
   Expected gain: ~10 → 20+ tok/s.
2. **Remove the per-MoE-layer host sync.** Keep a device-resident expert→slot map; send
   misses to a side queue that is serviced asynchronously. This is a prerequisite for 1.
3. **Prefetch with the shortcut.** The router reads the block *input*, so expert ids are
   known before the mixer runs. Issue NVMe/H2D fetches then and overlap them with GDP
   and attention. This hides most of the ~0.6 ms per miss.
4. **Better MXFP4 GEMV** (currently ~100 GB/s against ~500 for bf16): wider vector loads,
   one program per expert row-block for all 10 experts, and w1+w2 fusion.
5. **Chunked GDP prefill** (WY/UT-transform chunked form): GDP is 40% of prefill time.
6. **Store the trunk in FP8.** This is lossless only for the ~1.2B params that carry MXFP8
   scales, saving ~1.2 GB of VRAM, which is ~370 more expert slots or ~2.5% hit rate.
   *(Correction: I earlier estimated ~5 GB; the GDP projections have no FP8 scales.)*
7. DSA indexer, for correctness past 2,048 tokens of context.
8. MTP speculative decoding, once decode is no longer launch-bound.

### Disk usage

- `weights/experts.bin`: 47.9 GB on the root NVMe.
- `.venv`: ~15 GB on root.
- Original safetensors: 63.3 GB in `~/storage/models/nemochonk-nano-95b/`.
- Root had ~41 GB free after these.

## Running alongside other GPU services

The engine fills nearly all of a 32 GB card: about 8.4 GB of resident trunk, and every
remaining GiB beyond `--vram-reserve` becomes expert cache slots. Stop or unload any
other process using the GPU before starting it, or pass `--expert-slots N` to use less
(fewer slots mean a lower hit rate and slower decode).
