<p align="center">
  <img src="assets/quasar-logo-set/quasar-github-banner-16x9.png" alt="Quasar — Open-source AI inference engine" width="840" />
</p>

<h1 align="center">Quasar</h1>

<p align="center">
  <strong>Independent SM120 Blackwell Single-GPU LLM Inference Stack</strong><br/>
  NVFP4 KV Cache · Native FP4 Tensor-Core MoE · QSA 524K Long Context · Sub-200ms Multi-Agent Preemption
</p>

<p align="center">
  Built directly on upstream <a href="https://github.com/sgl-project/sglang">SGLang</a> + <a href="https://github.com/flashinfer-ai/flashinfer">FlashInfer 0.7.6+</a> — zero third-party downstream fork lock-in.
</p>

---

## Why Quasar?

**Quasar** (*Qwen Sparse Attention Runtime*) is an Apache-2.0 inference distribution tailored for running massive hybrid sparse-attention + linear-attention MoE models (starting with **Qwen3.8 Flash-Next 524K**) on a **single 96 GB NVIDIA RTX PRO 6000 Blackwell (SM120, 350 W)** with room for **16 concurrent agents** and a **1.58M-token KV pool**.

### Proven Production Performance (`Quasar v0.4.0`, 1× RTX PRO 6000 Blackwell 96 GB, 350 W)

| Metric | Result | Engine Feature |
|---|---:|---|
| **Single-stream Decode (`T=0`, C1)** | **323.2 tok/s** (`wall 0.90 s`) | `qf_moe<8>` + SM120 rowwise-FP8 `hc_mix2` + W8A16 GEMV + NEXTN 3-step |
| **Multi-agent Decode (`T=0`, C4 / C6 / C8 / C12 / C16)** | **812 / 973 / 1,183 / 1,366 / 1,604 tok/s** | `qf_moe_tc` SM120 FP4 TC MoE + 64-row W8A16 wide-verify + lever E′ `hc_mix_wide` |
| **Sampled Decode (`T=0.7`, C3 / C4 / C8 / C16)** | **635 / 758 / 1,057 / 1,497 tok/s** | Upstream `3f85a4d3` native rejection sampler + FlashInfer 0.7.6.post1 + FR-Spec 96K |
| **108K–110K Cold Prefill** | **12,641 – 12,690 tok/s** (`346.8 tok/s` decode) | Single-bucket Breakable Prefill CUDA Graph (`[2048]`) + fused QSA `InvScale` + FP8-TC `hc_mix` |
| **386K & 414K Cold Prefill + Needle Retrieval** | **12,665 tok/s** (`30.42 s`, **HIT**) / **12,034 tok/s** (`34.39 s`, **HIT**) | **SM120 native `--qsa-indexer-dtype fp8_e4m3`** + QSA NVFP4 KV + 524K YaRN ×2 |
| **C4 Warm 90K+4K Shared Prefix TTFT** | **1.273 s** (`114.3 tok/s` decode) | `--hybrid-cache-checkpoints-level 3` + Breakable Prefill Graph `[2048]` |
| **Multimodal VL & Anthropic Multi-Turn Thinking** | **PASS** (`0.098 s` Red PNG / `450` Turn-2 `#52560`) | Upstream SGLang `3f85a4d3` + automated `verify-quasar.py` regression gates |
| **KV Pool & Stability (524K YaRN, 1× 96 GB)** | **1,229,888 NVFP4 tokens** (`2,117 MiB` min free VRAM, 0 errors) | **+54,272 free KV tokens** via FP8 QSA Indexer + 97× FP8 HC + `mem=0.950` |

## Architecture & Repository Layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/PORTING_MATRIX.md](docs/PORTING_MATRIX.md).

```text
quasar/
├── quasar/csrc/          # SM120 CUDA: qf_moe.cu, qf_moe_tc.cu, mc_topk.cuh
├── quasar/kernels/       # Triton/Python: nvfp4_kv, sm120_online_fp8, wide_gemm, hc_mix_prefill, block_verify
├── quasar/runtime/       # Native SGLang hooks + `quasar` CLI
├── patches/sglang/       # Minimal git-apply-verified patches on upstream sgl-project/sglang@3f85a4d3
├── docker/Dockerfile     # Standalone CUDA 13.0.3 + PyTorch 2.14.1 + FlashInfer 0.7.6.post1 + SGLang + Quasar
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

- **v0.4.0 (Current — Promoted to Production on 1× RTX PRO 6000 Blackwell 96 GB, 350 W)**:
  - **Upstream Rebase + FlashInfer 0.7.6.post1**: Rebased cleanly onto `sgl-project/sglang@3f85a4d3` (all 5 patches zero-conflict) with matched `flashinfer-python==0.7.6.post1` + `flashinfer-jit-cache==0.7.6.post1`.
  - **SM120 Native `--qsa-indexer-dtype fp8_e4m3`** (now default): Unlocked SM120 FP8 QSA compressed indexer + 7-level TileLang FP8 prewarm (`19.4 s`), adding **+54,272 free KV tokens (`1,229,888` total)**, **+200 MiB VRAM headroom (`2,117 MiB` min free)**, **386K cold prefill `12,665 tok/s` (+10.6%, HIT)**, **414K cold prefill `12,034 tok/s` (HIT)**, and **C4 `812` / C6 `973` (+5.0%) / C16 `1,604` (+8.3% 2-run avg) / T=0.7 C3 `635` (+8.2%)**.
  - **Expanded Verification Suite**: Added Multimodal VL (PNG) and Anthropic `/v1/messages` multi-turn thinking (`#52560`) regression gates to `scripts/verify-quasar.py`.
- **v0.3.1**: Single-bucket Breakable Prefill CUDA Graph (`--cuda-graph-bs-prefill 2048`), fused TileLang QSA prefill `InvScale`, honest A/B pruning (`QUASAR_FUSED_DRAFT_SAMPLE=0`), GitHub Actions CI, and `scripts/rebase-sglang.sh`.
- **v0.3.0**: First production-promoted zero-dependency release (97× online rowwise-FP8 HC decode+prefill, 7-level QSA prefill prewarm, SM120 grouped decode MQA).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
