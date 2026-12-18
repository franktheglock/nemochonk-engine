# nemochonk-engine

A from-scratch inference engine for **Mistral 5 Nano Preview**
(`mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95.2B total / 6.7B active, MXFP4 routed experts)
that runs on one HP Z6 G4: Xeon Gold 6138, 32 GB RAM, Radeon Pro V620 32 GB (gfx1030,
no FP4/FP8 hardware).

It is a plain PyTorch (ROCm) and Triton implementation of the full text path:

- 3-stream wide residual
- 32 Gated-DeltaProduct linear-attention blocks
- 8 NoPE MQA attention blocks
- 28 latent shortcut-MoE blocks with 512 MXFP4 experts each
- 4 dense FFNs
- fp32 LM head

It includes its own safetensors reader, the Tekken tokenizer, a 3-tier expert store
(VRAM → host RAM → NVMe/HDD), and a fused MXFP4 dequant+GEMV Triton kernel for RDNA2.
No vLLM code runs at inference time. The reference fork was read to recover the
architecture's semantics, and its pure-PyTorch fallbacks serve as a test oracle (see
`tests/oracle_vllm.py`).

See **NOTES.md** for the architecture write-up, validation, and measured results.

## Results (measured on the Z6 G4 / V620)

| | |
|---|---|
| decode, warm expert cache | **7.4–8.7 tok/s** on varied text, up to 11.7 tok/s on repetitive text |
| TTFT | 10.3–10.9 s for 25–64 prompt tokens; 20.8 s for 512 (~25 tok/s prefill) |
| peak memory | 11.3–12.4 GiB RSS, 30.2 GiB VRAM (fills the card with expert slots by design) |
| expert cache | 6,846 VRAM slots + 2,570 host-RAM slots; 95–99.5% VRAM hits while decoding |
| quality | logits cos 0.9999 vs an independent CPU fp32 path; perplexity 1.32 on memorized Dickens, 10.3 on unseen prose; coherent chat with reasoning |

Context is limited to 2,048 tokens for exact results, because the DSA indexer is not
implemented. Details, validation and the ranked optimization roadmap are in NOTES.md.

## Setup

```bash
cd ~/nemochonk-engine
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/rocm6.4
uv pip install --python .venv/bin/python numpy safetensors tiktoken mistral_common pytest einops huggingface_hub hf_xet

# weights (63.3 GB) on the big disk
.venv/bin/hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/storage/models/nemochonk-nano-95b

# strongly recommended: repack the 47.9 GB of routed experts onto NVMe
# (one page-aligned 3.34 MB record per expert; random reads ~50x faster than the HDD)
.venv/bin/python repack_experts.py            # writes weights/experts.bin (+ .json with CRCs)
.venv/bin/python repack_experts.py --verify   # optional integrity check
```

The engine needs most of the V620's 32 GB. Free the GPU first (see NOTES.md,
"Services stopped").

## Run

```bash
# plain completion, greedy
.venv/bin/python run.py generate --prompt "The capital of France is" -n 32

# chat template (Tekken v15, with [MODEL_SETTINGS] reasoning effort)
.venv/bin/python run.py chat --prompt "How many primes are there below 100?" --reasoning low -n 256

# sampling as recommended by the model card
.venv/bin/python run.py chat --prompt "..." --temperature 1.0 --min-p 0.005 -n 256

# teacher-forced perplexity on a file
.venv/bin/python run.py ppl --file eval/fresh.txt

# benchmark: TTFT, decode tok/s, peak RAM/VRAM, expert-cache hit rates, time breakdown
.venv/bin/python run.py bench --prompt-len 64 -n 64 --json logs/bench.json

# record which experts a workload uses, then preload them at the next start
.venv/bin/python run.py bench -n 128 --save-profile weights/profile.json
.venv/bin/python run.py chat --prompt "..." --warm-profile weights/profile.json
```

Useful flags:

| flag | meaning |
|---|---|
| `--numerics mxfp8` (default) / `bf16` | mxfp8 emulates the reference's MXFP8 trunk and MXFP4×MXFP8 experts; bf16 uses the master weights |
| `--expert-slots N` | VRAM expert slots (3.34 MB each). Default: fill free VRAM minus `--vram-reserve` (2 GiB) |
| `--host-cache-gb G` | host-RAM expert tier. Default: min(8, MemAvailable − 10) |
| `--expert-pack PATH` | repacked expert file. Default `weights/experts.bin`, used if present, else the safetensors on disk |
| `--device cpu` | pure CPU fp32 reference path (slow; for validation) |
| `--blocks N` | run only the first N decoder blocks (debugging) |

## Tests and validation

```bash
.venv/bin/python -m pytest -q tests/                  # unit + toy-model end-to-end (GPU tests skip without a GPU)
.venv/bin/python validate.py --numerics bf16          # real weights: GPU fast path vs CPU fp32 path, per block
```

## Layout

```
nemochonk/config.py      params.json -> block specs (hybrid pattern parsing)
nemochonk/st.py          zero-copy mmap safetensors reader
nemochonk/numerics.py    MXFP4 decode, MXFP8 fake-quant, norms, clamped relu^2
nemochonk/model.py       the forward pass (wide residual, GDP, MQA, MoE, head)
nemochonk/experts.py     3-tier expert store (VRAM LRU slots / host RAM / NVMe pack or HDD)
nemochonk/kernels.py     Triton fused MXFP4 dequant + GEMV (gfx1030)
nemochonk/tokenizer.py   Tekken v15 tokenizer + chat template
run.py                   CLI: generate / chat / ppl / bench
validate.py              GPU vs CPU-fp32 block-by-block comparison
repack_experts.py        experts -> one flat page-aligned file on fast storage
tests/                   oracle tests vs reference math, kernel tests, toy-checkpoint e2e
```
