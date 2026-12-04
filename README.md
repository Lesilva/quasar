<p align="center">
  <img src="assets/quasar-logo-set/quasar-github-banner-16x9.png" alt="Quasar — Open-source AI inference engine" width="840" />
</p>

<h1 align="center">Quasar</h1>

<p align="center">
  <strong>Independent SM120 Blackwell Single-GPU LLM Inference Stack</strong><br/>
  NVFP4 KV Cache · Native FP4 Tensor-Core MoE · QSA 524K Long Context · Sub-200ms Multi-Agent Preemption
</p>

<p align="center">
  Built directly on upstream <a href="https://github.com/sgl-project/sglang">SGLang</a> + <a href="https://github.com/flashinfer-ai/flashinfer">FlashInfer 0.7.5+</a> — zero third-party downstream fork lock-in.
</p>

---

## Why Quasar?

**Quasar** (*Qwen Sparse Attention Runtime*) is an Apache-2.0 inference distribution tailored for running massive hybrid sparse-attention + linear-attention MoE models (starting with **Qwen3.8 Flash-Next 524K**) on a **single 96 GB NVIDIA RTX PRO 6000 Blackwell (SM120, 350 W)** with room for **16 concurrent agents** and a **1.58M-token KV pool**.

### Proven Production Performance (1× RTX PRO 6000 Blackwell 96 GB, 350 W)

| Metric | Result | Engine Feature |
|---|---:|---|
| **Single-stream Decode (`T=0`, C1)** | **316.4 tok/s** | `qf_moe<8>` + SM120 W8A16 GEMV + NEXTN 3-step |
| **Multi-agent Decode (`T=0`, C3 / C8 / C16)** | **647 / 1,150 / 1,662 tok/s** | `qf_moe_tc` SM120 hardware `mxf4nvf4` TC MoE (100% bit-exact to CUTLASS) + 64-row wide-verify |
| **126K Cold Prefill** | **13,018 tok/s** (peak `13,455 tok/s`) | Prefill `hc_mix` FP8-TC + 6-in-1 GDN prep + packed PLE conv |
| **386K Cold Prefill + Needle Retrieval** | **12,172 tok/s** (`31.65 s`), **372 tok/s** decode, **HIT** | QSA NVFP4 KV + split-K fused MQA |
| **Mid-126K Short Subagent Preemption** | **0.180 s TTFT** (`0.335 s` total) | Prefill-share mixed chunking (`#new-seq: 3`) + zero-OOM packed PLE conv |
| **KV Cache Pool (524K YaRN, 1× 96 GB)** | **1,577,472 tokens** (`2.73 GiB` min free VRAM) | QSA NVFP4 KV (-41% KV VRAM) + SM120 Online FP8 |

## Architecture & Repository Layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/PORTING_MATRIX.md](docs/PORTING_MATRIX.md).

```text
quasar/
├── quasar/csrc/          # SM120 CUDA: qf_moe.cu, qf_moe_tc.cu, mc_topk.cuh
├── quasar/kernels/       # Triton/Python: nvfp4_kv, sm120_online_fp8, wide_gemm, hc_mix_prefill, block_verify
├── quasar/runtime/       # Native SGLang hooks + `quasar` CLI
├── patches/sglang/       # Minimal git-apply-verified patches on upstream sgl-project/sglang@79bc8ce8
├── docker/Dockerfile     # Standalone CUDA 13.0.3 + PyTorch 2.14.1 + FlashInfer 0.7.5.post1 + SGLang + Quasar
├── scripts/              # build-image.sh, serve-pro6000.sh, verify-quasar.py
└── tests/                # Static, patch-apply, and GPU SM120 parity tests
```

## Quick Start

```bash
# 1. Build standalone SM120 image (no downstream base image required)
./scripts/build-image.sh

# 2. Launch on 1x RTX PRO 6000 Blackwell (96 GB, 350 W)
MODEL_DIR=/path/to/checkpoint ./scripts/serve-pro6000.sh

# 3. Verify repo & upstream patch integrity locally
python3 tests/test_quasar_repo.py
```

## Roadmap & Maiden Flight (RTX PRO 6000 Blackwell SM120)

- **v0.2.2 (Current — Maiden-Flight Verified)**: Built and live-benchmarked standalone on `1× RTX PRO 6000 Blackwell 96 GB (350 W)` directly on upstream `sgl-project/sglang@79bc8ce8` + `PyTorch 2.14.1+cu130` + `Triton 3.8.0` + `FlashInfer 0.7.5.post1` (0-dependency on Pennyroyal):
  - **Maiden-flight A/B highlights (`quasar:0.2.1-sm120`)**: `T=0` C2 **496.3 tok/s** (+9.3%), C3 **647.9 tok/s**, C4 **736.5 tok/s** (+2.9%), C8 **1,119.4 tok/s**, C12 **1,380.5 tok/s**; `T=0.7` C4 **748.3 tok/s** (+3.8%); warm-JIT **129.6K cold prefill `13,076 tok/s`** (`9.91 s`, peak chunk `13,430 tok/s`, decode `307.2 tok/s`); **1,442,944 NVFP4 KV tokens**; full functional pass (Math, Chinese, `qwen3_coder` tool calling, Anthropic `/v1/messages` thinking HTTP 200, 0 runtime errors).
  - **Folded into v0.2.2**: `logits_processor.py` rowwise-FP8 `lm_head` dispatch, `eagle_worker_v2.py` FR-Spec `select_rowwise_weight_rows`, `[1, N]` dense FP8 `weight_scale` dispatch for `w8a16_gemv` & `wide_gemm`, Triton 3.8 `USE_PDL` constexpr helper, `--mem-fraction-static 0.955` VRAM headroom default, and `--hybrid-cache-checkpoints-level 3` for multi-checkpoint Mamba prefix caching.
- **v0.3.0 (Next)**: Wire decode `hc_mix2_triton` (lever E'), prewarm QSA long-context JIT buckets to eliminate first-run 65K–88K compile pauses, close the remaining C1/C16 decode delta, and run full 386K needle + 128K subagent preemption promotion gate.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
