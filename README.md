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

### Proven Production Performance (`Quasar v0.3.0`, 1× RTX PRO 6000 Blackwell 96 GB, 350 W)

| Metric | Result | Engine Feature |
|---|---:|---|
| **Single-stream Decode (`T=0`, C1)** | **303.8 tok/s** | `qf_moe<8>` + SM120 rowwise-FP8 `hc_mix2` + W8A16 GEMV + NEXTN 3-step |
| **Multi-agent Decode (`T=0`, C4 / C6 / C8 / C12 / C16)** | **777 / 972 / 1,185 / 1,427 / 1,621 tok/s** | `qf_moe_tc` SM120 FP4 TC MoE + 64-row W8A16 wide-verify + lever E′ `hc_mix_wide` |
| **Sampled Decode (`T=0.7`, C3 / C4 / C8 / C16)** | **645 / 803 / 1,093 / 1,538 tok/s** | Rejection sampling + FR-Spec 96K (`select_rowwise_weight_rows`) + 4-row grouped SM120 QSA MQA |
| **108K / 153K Cold Prefill** | **12,563 – 12,803 tok/s** (`335 tok/s` decode) | Prefill `hc_mix` FP8-TC + FlashInfer GDN 0.0 s prewarm + 7-bucket TileLang QSA prewarm |
| **460K Cold Prefill + Needle Retrieval** | **11,434 tok/s** (`40.24 s`), **364.5 tok/s** decode, **HIT** | QSA NVFP4 KV + 524K YaRN ×2 |
| **Mid-153K 2× Short Subagent Preemption** | **0.242 s TTFT** (zero head-of-line stall) | `--schedule-policy shortest-prefill-first` + `--prefill-decode-interval 1` |
| **KV Pool & Stability (524K YaRN, 1× 96 GB)** | **1,228,992 NVFP4 tokens** (`2,171 MiB` min free VRAM, 0 errors) | QSA NVFP4 KV + 97× FP8 HC + Mamba 64 slots (`checkpoints-level 3`) + `mem=0.955` |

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

## Releases & Production Status

- **v0.3.0 (Current — Promoted to Production on 1× RTX PRO 6000 Blackwell 96 GB, 350 W)**:
  - **Zero external `.py` mounts, zero downstream fork lock-in**: built directly on `CUDA 13.0.3` + `PyTorch 2.14.1+cu130` + `Triton 3.8.0` + `FlashInfer 0.7.5.post1` + `TileLang 0.1.12` + `sgl-project/sglang@79bc8ce8` + 5 surgical patches (`0001`–`0005`) + AOT SM120 `qfuse_ext.so`.
  - **All v0.3.0 additions**: online rowwise-FP8 quantization of all 97 `GatedResidual` HyperConnection mix pairs (~635 MB VRAM saved, target weights down to `70.64 GB`), unified `hyperconnection.py` dispatch (`1..64` row `hc_norm_mix2` + lever E′ `hc_mix_wide` + `>=256` row `hc_norm_mix_prefill` FP8-TC + safe FP8 fallback), 7-level TileLang QSA prefill `key_splits` startup prewarm (`0.2 s`), SM120 4-row grouped QSA decode MQA (`16..380` rows), `--mem-fraction-static 0.955`, and `--hybrid-cache-checkpoints-level 3`.
  - **Full promotion gate passed**: `T=0` C4 `+2.1%–8.5%`, C6 `+7.9%`, C8 `+4.8%–6.4%`, C12 `+4.0%`, C16 `1,620.6 tok/s` (`wall -3.6%`); `T=0.7` C3 `+3.7%–7.2%`, C4 `+11.4%`; 108K cold prefill `12,563 tok/s` (`dec 335.0 tok/s`, `+3.7%`); 153K mid-prefill 2× short subagent `TTFT = 0.242 s`; **460K cold prefill `11,434 tok/s` + needle HIT (`dec 364.5 tok/s`)**; `2,171 MiB` min free VRAM; `accept_length = 2.820` (`70.0%` accept rate); 0 runtime errors.
- **v0.2.2**: Maiden-flight stabilization (`logits_processor.py` FP8 `lm_head`, FR-Spec `select_rowwise_weight_rows`, `[1, N]` dense FP8 `weight_scale`, Triton 3.8 PDL).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
