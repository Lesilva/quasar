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

### Proven Production Performance (`Quasar v0.3.1`, 1× RTX PRO 6000 Blackwell 96 GB, 350 W)

| Metric | Result | Engine Feature |
|---|---:|---|
| **Single-stream Decode (`T=0`, C1)** | **332.9 tok/s** (`wall 0.87 s`) | `qf_moe<8>` + SM120 rowwise-FP8 `hc_mix2` + W8A16 GEMV + NEXTN 3-step |
| **Multi-agent Decode (`T=0`, C3 / C4 / C8 / C12 / C16)** | **650 / 779 / 1,192 / 1,460 / 1,614 tok/s** (peak batch `1,904 tok/s`) | `qf_moe_tc` SM120 FP4 TC MoE + 64-row W8A16 wide-verify + lever E′ `hc_mix_wide` |
| **Sampled Decode (`T=0.7`, C4 / C8 / C16)** | **779 / 1,067 / 1,539 tok/s** | Upstream native rejection sampler + FR-Spec 96K + 4-row grouped SM120 QSA MQA |
| **103K–111K Cold Prefill** | **12,638 – 13,220 tok/s** (`334–365 tok/s` decode) | **Single-bucket Breakable Prefill CUDA Graph (`[2048]`)** + fused QSA `InvScale` + FP8-TC `hc_mix` |
| **460K Cold Prefill + Needle Retrieval** | **11,673 tok/s** (`39.41 s`), **363.4 tok/s** decode, **HIT** | QSA NVFP4 KV + 524K YaRN ×2 + Breakable Prefill Graph `[2048]` |
| **C4 Warm 90K+4K Shared Prefix TTFT** | **1.254 s** | `--hybrid-cache-checkpoints-level 3` + Breakable Prefill Graph `[2048]` |
| **KV Pool & Stability (524K YaRN, 1× 96 GB)** | **1,175,616 NVFP4 tokens** (`2,021 MiB` min free VRAM, 0 errors) | QSA NVFP4 KV + 97× FP8 HC + Mamba 64 slots + `mem=0.950` |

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

- **v0.3.1 (Current — Promoted to Production on 1× RTX PRO 6000 Blackwell 96 GB, 350 W)**:
  - **Single-bucket Breakable Prefill CUDA Graph (`--cuda-graph-bs-prefill 2048`)** + **Fused TileLang QSA Prefill `InvScale`** (eliminates the full-buffer FP32 `logits.div_` pass across all 12 QSA layers): warm 103K cold prefill hits **13,220 tok/s**, 460K cold prefill drops to **39.41 s (`11,673 tok/s`, HIT)**, C4 warm 90K+4K TTFT drops to **1.254 s**, and `T=0` reaches **C1 332.9 / C8 1,191.9 / C12 1,459.7 / C16 1,614.1 tok/s** (`2,021 MiB` min free VRAM at `mem=0.950`, 0 runtime errors).
  - **Honest A/B pruning**: `QUASAR_FUSED_DRAFT_SAMPLE=1` regressed `T=0.7` by −10% to −14% vs upstream `sglang@79bc8ce8` native sampler and is defaulted **off (`0`)**.
  - Added GitHub Actions CI (`.github/workflows/ci.yml`) and `scripts/rebase-sglang.sh`.
- **v0.3.0**: First production-promoted zero-dependency release (97× online rowwise-FP8 HC decode+prefill, 7-level QSA prefill prewarm, SM120 grouped decode MQA).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
