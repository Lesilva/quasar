<p align="center">
  <img src="assets/quasar-logo-set/quasar-github-banner-16x9.png" alt="Quasar — Open-source AI inference engine" width="840" />
</p>

<h1 align="center">Quasar</h1>

<p align="center">
  <strong>Independent SM120 Blackwell Single-GPU LLM Inference Stack</strong><br/>
  NVFP4 KV Cache · Native FP4 Tensor-Core MoE · QSA 524K–1M Long Context · Sub-200ms Multi-Agent Preemption
</p>

<p align="center">
  Built directly on upstream <a href="https://github.com/sgl-project/sglang">SGLang</a> + <a href="https://github.com/flashinfer-ai/flashinfer">FlashInfer 0.7.6+</a> — zero third-party downstream fork lock-in.
</p>

---

## Why Quasar?

**Quasar** (*Qwen Sparse Attention Runtime*) is an Apache-2.0 inference distribution tailored for running massive hybrid sparse-attention + linear-attention MoE models (**Qwen3.8 Flash-Next 524K** and **Qwen4-35B-A3B Native 1M**) on a **single 96 GB NVIDIA RTX PRO 6000 Blackwell (SM120, 350 W)** with room for **16 concurrent agents** and up to a **4M-token NVFP4 KV pool**.

### Proven Production Performance (`Quasar v0.6.0`, 1× RTX PRO 6000 Blackwell 96 GB, 350 W)

#### A. `Qwen4-35B-A3B-NVFP4` (`--profile qwen4-35b-1m`, Native 1M Context, GPU-Resident FP8 PLE)

| Metric | Result | Engine Feature |
|---|---:|---|
| **Single-stream Decode (`T=0`, C1)** | **375.2 tok/s** (`wall 0.73 s`) | Dual-shape SM120 `qf_moe<2048,512,8>` + FP8 `hc_mix2` + W8A16 GEMV + GPU-resident FP8 PLE |
| **Multi-agent Decode (`T=0`, C4 / C8 / C12 / C16)** | **1,059 / 1,587 / 1,994 / 2,417 tok/s** (`wall 1.81 s`) | Dual-shape SM120 FP4 TC `qf_moe_tc<2048,512,8>` + 64-row W8A16 wide-verify + `hc_mix_wide` |
| **Sampled Decode (`T=0.7`, C3 / C4 / C8 / C16)** | **793 / 982 / 1,466 / 2,183 tok/s** | Upstream `3f85a4d3` + PR `#55220` + FlashInfer 0.7.6.post1 |
| **111K Cold Prefill** | **24,435 tok/s** (`4.56 s`, `398.6 tok/s` decode) | Breakable Prefill CUDA Graph `[2048]` + FP8 QSA Indexer + FP8-TC `hc_mix` (`hs=2048`) |
| **386K & 845K (Native 1M) Cold Needle Retrieval** | **22,371 tok/s** (`17.22 s`, **HIT**) / **18,404 tok/s** (`45.92 s`, **HIT**) | Native 1,048,576 ctx + SM120 `--qsa-indexer-dtype fp8_e4m3` + QSA NVFP4 KV |
| **C4 Warm 90K+4K Shared Prefix TTFT** | **0.621 s** (`173.2 tok/s` decode) | `--hybrid-cache-checkpoints-level 3` + Breakable Prefill Graph `[2048]` |
| **Multimodal VL & Anthropic Multi-Turn Thinking** | **PASS** (`0.049 s` Red PNG / `450` Turn-2 `#52560`) | Native `Qwen4Tokenizer` + thinking/effort precedence fix |
| **KV Pool & VRAM Margin (Native 1M, 1× 96 GB)** | **4,000,000 NVFP4 tokens** (**33.2 GiB free VRAM**, 0 errors) | GPU-resident FP8 PLE + 81× FP8 HC + 177× online FP8 linears (`101 s` cold boot) |

#### B. `Qwen3.8 Flash-Next 524K NVFP4` (`--profile qwen38-512k`, YaRN ×2, Host-Offloaded PLE)

| Metric | Result | Engine Feature |
|---|---:|---|
| **Single-stream Decode (`T=0`, C1)** | **323.2 tok/s** (`wall 0.90 s`) | `qf_moe<8>` + SM120 rowwise-FP8 `hc_mix2` + W8A16 GEMV + NEXTN 3-step |
| **Multi-agent Decode (`T=0`, C4 / C6 / C8 / C12 / C16)** | **812 / 973 / 1,183 / 1,366 / 1,604 tok/s** | `qf_moe_tc` SM120 FP4 TC MoE + 64-row W8A16 wide-verify + lever E′ `hc_mix_wide` |
| **Sampled Decode (`T=0.7`, C3 / C4 / C8 / C16)** | **635 / 758 / 1,057 / 1,497 tok/s** | Upstream `3f85a4d3` native rejection sampler + FlashInfer 0.7.6.post1 + FR-Spec 96K |
| **108K–110K Cold Prefill** | **12,641 – 12,690 tok/s** (`346.8 tok/s` decode) | Single-bucket Breakable Prefill CUDA Graph (`[2048]`) + fused QSA `InvScale` + FP8-TC `hc_mix` |
| **386K & 414K Cold Prefill + Needle Retrieval** | **12,665 tok/s** (`30.42 s`, **HIT**) / **12,034 tok/s** (`34.39 s`, **HIT**) | **SM120 native `--qsa-indexer-dtype fp8_e4m3`** + QSA NVFP4 KV + 524K YaRN ×2 |
| **C4 Warm 90K+4K Shared Prefix TTFT** | **1.273 s** (`114.3 tok/s` decode) | `--hybrid-cache-checkpoints-level 3` + Breakable Prefill Graph `[2048]` |
| **Multimodal VL & Anthropic Multi-Turn Thinking** | **PASS** (`0.098 s` Red PNG / `450` Turn-2 `#52560`) | Upstream SGLang `3f85a4d3` + automated `verify-quasar.py` regression gates |
| **KV Pool & Stability (524K YaRN, 1× 96 GB)** | **1,402,496 NVFP4 tokens** (`1,281 MiB` min free VRAM, 0 errors) | **Storage-only `QSANVFP4KVCacheMethod`** (+173K free KV tokens, zero dead `dq` buffer) + FP8 QSA Indexer + 97× FP8 HC + `mem=0.950` |

## Architecture & Repository Layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/PORTING_MATRIX.md](docs/PORTING_MATRIX.md).

```text
quasar/
├── quasar/csrc/          # SM120 CUDA: qf_moe.cu, qf_moe_tc.cu, mc_topk.cuh
├── quasar/kernels/       # Triton/Python: nvfp4_kv, sm120_online_fp8, wide_gemm, hc_mix_prefill, block_verify
├── quasar/runtime/       # Native SGLang hooks + `quasar` CLI
├── patches/sglang/       # Minimal git-apply-verified patches on upstream sgl-project/sglang@3f85a4d3
├── docker/Dockerfile     # Standalone CUDA 13.0.3 + PyTorch 2.14.1 + FlashInfer 0.7.6.post1 + SGLang + Quasar
├── scripts/              # build-image.sh, serve-pro6000.sh, serve-qwen4-35b.sh, verify-quasar.py
└── tests/                # Static, patch-apply, and GPU SM120 parity tests
```

## Quick Start

```bash
# 1. Build one unified standalone SM120 image (supports both Qwen3.8 & Qwen4-35B-A3B)
./scripts/build-image.sh

# 2. Switch models at deploy time via --model (or auto-detect from checkpoint config.json)
./scripts/serve-pro6000.sh --model qwen38    --model-dir /path/to/qwen38-nvfp4
./scripts/serve-pro6000.sh --model qwen4-35b --model-dir /path/to/qwen4-35b-a3b-nvfp4
./scripts/serve-pro6000.sh --model auto      --model-dir /path/to/any-qwen-checkpoint

# Or directly via `quasar serve --profile auto|qwen38|qwen4-35b`
docker run --gpus device=0 ... quasar:0.6.0-sm120 serve --profile qwen4-35b --model-path /models/nvfp4

# 3. Verify repo, CLI profiles, and upstream patch integrity locally
python3 tests/test_quasar_repo.py
```

## Releases & Production Status

- **v0.6.0 (Current — Storage-Only QSA NVFP4 KV Fix + Dual-Model Speed Polish)**:
  - **Eliminated `dq_k_buffer + dq_v_buffer` VRAM Leak (`0004` patch)**: Fixed `maybe_qsa_nvfp4_quant_name()` using `parse_qsa_profile(hf_config)` in BOTH `kv_cache_configurator.py` (allocator) and `pool_configurator.py` (cell-size profiler), plus registered `QSANVFP4KVCacheMethod` in `KV_CACHE_ATTENTION_ACCESS_REGISTRY`. Reclaims **`1.18 GiB`** on Qwen3.8 (**`1,229,888` → `1,402,496` NVFP4 KV tokens**, **+172,608 tokens / +14.0%** at identical `mem=0.950` & `9.53 GB` KV budget, full 16 concurrency, Breakable Prefill Graph `[2048]`, `1,281 MiB` min free VRAM, 386K needle `12,686 tok/s` HIT, `accept_length=2.920`, 0 errors) and **`3.82 GiB`** on Qwen4-35B-A3B 4M pool!
  - **Qwen4-35B-A3B `w8a16_gemv` Tuning**: Added tuned `K=2048` `M=1/4/16` broadcast/tile entries (`USE_DOT=False` at `M=1`) to `quasar/kernels/w8a16_gemv.py`.
- **v0.5.1**: Unified parameter-switchable dual-model deployment (`--profile/--model auto|qwen38|qwen4-35b`).
- **v0.5.0 (Dual-Model SM120 Stack: Qwen3.8-512K + Qwen4-35B-A3B Native 1M)**:
  - **First-class `Qwen4-35B-A3B` Native 1M Support**: Clean `0006` patch ported from upstream PR `#55220` onto `sglang@3f85a4d3` plus an upstream bugfix resolving `enable_thinking=False` / `reasoning_effort="none"` precedence against server defaults.
  - **Dual-Shape SM120 Kernels**: Templated `qf_moe.cu` and `qf_moe_tc.cu` to AOT-compile BOTH `<2560, 640, 10>` (Qwen3.8) and `<2048, 512, 8>` (Qwen4-35B-A3B); generalized `hc_mix2_triton`, `hc_mix_wide`, `hc_mix_prefill`, `sm120_online_fp8`, and `wide_gemm` for `hs=2048, R=256`.
  - **Verified `Qwen4-35B-A3B-NVFP4` Benchmarks (1× 96 GB, 350 W, GPU-resident FP8 PLE)**: **4,000,000 NVFP4 KV tokens** with **33.2 GiB free VRAM**, `T=0` **C1 375 / C4 1,059 / C8 1,587 / C12 1,994 / C16 2,417 tok/s**, `T=0.7` **C16 2,183 tok/s**, **111K prefill 24,435 tok/s (`4.56 s`)**, **386K needle 22,371 tok/s (`17.22 s`, HIT)**, **845K native 1M needle 18,404 tok/s (`45.92 s`, HIT)**, VL Red PNG `0.049 s`, Anthropic multi-turn thinking PASS, 0 errors.
  - Added `--profile qwen38-512k | qwen4-35b-1m`, `--ple-resident`, and `scripts/serve-qwen4-35b.sh` (drop-in ready for both official RadixArk and future uncensored NVFP4 checkpoints).
- **v0.4.0 (Production on Qwen3.8 Flash-Next 524K)**:
  - **Upstream Rebase + FlashInfer 0.7.6.post1**: Rebased cleanly onto `sgl-project/sglang@3f85a4d3` (all 5 patches zero-conflict) with matched `flashinfer-python==0.7.6.post1` + `flashinfer-jit-cache==0.7.6.post1`.
  - **SM120 Native `--qsa-indexer-dtype fp8_e4m3`** (now default): Unlocked SM120 FP8 QSA compressed indexer + 7-level TileLang FP8 prewarm (`19.4 s`), adding **+54,272 free KV tokens (`1,229,888` total)**, **+200 MiB VRAM headroom (`2,117 MiB` min free)**, **386K cold prefill `12,665 tok/s` (+10.6%, HIT)**, **414K cold prefill `12,034 tok/s` (HIT)**, and **C4 `812` / C6 `973` (+5.0%) / C16 `1,604` (+8.3% 2-run avg) / T=0.7 C3 `635` (+8.2%)**.
  - **Expanded Verification Suite**: Added Multimodal VL (PNG) and Anthropic `/v1/messages` multi-turn thinking (`#52560`) regression gates to `scripts/verify-quasar.py`.
- **v0.3.1**: Single-bucket Breakable Prefill CUDA Graph (`--cuda-graph-bs-prefill 2048`), fused TileLang QSA prefill `InvScale`, honest A/B pruning (`QUASAR_FUSED_DRAFT_SAMPLE=0`), GitHub Actions CI, and `scripts/rebase-sglang.sh`.
- **v0.3.0**: First production-promoted zero-dependency release (97× online rowwise-FP8 HC decode+prefill, 7-level QSA prefill prewarm, SM120 grouped decode MQA).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
