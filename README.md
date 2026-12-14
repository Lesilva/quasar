<p align="center">
  <img src="assets/quasar-logo-set/quasar-github-banner-16x9.png" alt="Quasar — Open-source AI inference engine" width="840" />
</p>

<h1 align="center">Quasar</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <strong>Independent Blackwell SM12x LLM Inference Stack (Single- & Multi-GPU)</strong><br/>
  NVFP4 KV Cache (1.71M–8M) · Native FP4 Tensor-Core MoE · DFlash2 & NEXTN · QSA 524K–1M · Host-RAM NVFP4 HiCache
</p>

<p align="center">
  Built directly on upstream <a href="https://github.com/sgl-project/sglang">SGLang</a> + <a href="https://github.com/flashinfer-ai/flashinfer">FlashInfer 0.7.6+</a> — zero third-party downstream fork lock-in.
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Lesilva/quasar/blob/main/notebooks/Quasar_Colab_G4.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab (G4 RTX PRO 6000 96 GB)" />
  </a>
  <a href="https://github.com/Lesilva/quasar/pkgs/container/quasar">
    <img src="https://img.shields.io/badge/GHCR-ghcr.io%2Flesilva%2Fquasar%3Alatest-2563eb?logo=docker&logoColor=white" alt="GHCR Prebuilt SM12x Image" />
  </a>
  <a href="docs/CLOUD_DEPLOY.md">
    <img src="https://img.shields.io/badge/Cloud_Deploy-RunPod_%7C_Vast.ai-7c3aed" alt="RunPod & Vast.ai Zero-Build Templates" />
  </a>
  <a href="docs/BENCHMARKS.md">
    <img src="https://img.shields.io/badge/Leaderboard-SM12x_Benchmarks-10b981" alt="Community Hardware Leaderboard" />
  </a>
</p>

---

## Why Quasar?

**Quasar** (*Qwen Sparse Attention Runtime*) is an Apache-2.0 inference distribution built on upstream SGLang + FlashInfer for running massive hybrid sparse-attention + linear-attention MoE models (**Qwen3.8 Flash-Next 524K** `qwen38-flash-next`, **Qwen4-35B-A3B Native 1M** `qwen4-35b-a3b`, and future Qwen4 variants) — plus any standard HuggingFace model (**Llama / DeepSeek / Gemma / Qwen3 / BF16 / FP8** via `--profile generic` auto-detection) — across NVIDIA Blackwell SM12x GPUs with automatic hardware detection (`quasar doctor`) and capability-gated fallback on **SM121 (DGX Spark)**, **SM100 (B200)**, and **SM90 (H100)**.

### Proven Production Performance (`Quasar v0.25.0`, 1× RTX PRO 6000 Blackwell 96 GB, 350 W)

<p align="center">
  <img src="assets/bench-card-qwen4-pro6000.svg" alt="Quasar Qwen4-35B-A3B RTX PRO 6000 Benchmark Card" width="49%" />
  <img src="assets/bench-card-qwen38-pro6000.svg" alt="Quasar Qwen3.8-Flash-Next RTX PRO 6000 Benchmark Card" width="49%" />
</p>

#### Same-GPU Four-Way Multi-Agent Head-to-Head (`2026-12-09`, `Qwen4-35B-A3B` NVFP4, 350 W)

Measured on the exact same RTX PRO 6000 (350 W) using `quasar bench --suite agent --agent-prefix-tokens 16000 --max-tokens 128` (`~19K` shared repo prefix, 3-turn SSE: `T1 Cold → T2 Tool → T3 Patch`) + `C16` burst (`256 tok`) across each engine's latest `2026-12-09` build (full 4-arm breakdown + single-stream/438K suite in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Multi-Agent Metric (`Qwen4-35B-A3B-NVFP4`, True SSE) | Upstream SGLang `main` (`3517ced1`, `fp8`+`NEXTN`) | Basalt `main` `cc674b3` (`nvfp4` / `int8`, `1M`) | **Quasar `v0.19.11`** (`8.0M` NVFP4 + AOT `ZenMoE` + `0032/0033`) | Quasar vs Upstream SGLang | Quasar vs Basalt `cc674b3` |
|---|---:|---:|---:|---:|---|
| **GPU KV Pool / Ready Free VRAM** | `4.76M` / `3.3 GB` | `1.05M` (lazy alloc; **`~1 s` API boot**) | **`8.00M` / `19.6 GB` free** (`113 s` warm) | **`1.68×` KV · `5.9×` VRAM** | `7.6×` pre-alloc KV · Basalt faster boot |
| **C4 · T1 Cold / T2 Tool / T3 Patch TTFT** | `4,236 / 3,477 / 3,699 ms` | `735 / 289 / 146 ms` (best) | **`654 / 126 / 114 ms`** (`5.46×` cache!) | **`6.5× / 27.6× / 32.5×`** | **`1.12× / 2.30× / 1.28×` lower TTFT** |
| **C4 · T2 Tool / T3 Patch Agg** | `121.0 / 115.5 tok/s` | `701.3` / **`860.5 tok/s`** | **`876.1`** / `803.1 tok/s` | **`7.24× / 6.95×`** | **`+24.9%` T2** · Basalt `+7.1%` T3 |
| **C8 · T1 Cold / T2 Tool / T3 Patch TTFT** | `1,582 / 246 / 285 ms` | `889 / 507 / 284 ms` (best) | **`725 / 136 / 120 ms`** (`5.68×` cache!) | **`2.18× / 1.81× / 2.38×`** | **`1.23× / 3.74× / 2.37×` lower TTFT** |
| **C8 · T1 / T2 / T3 Agg** | `416 / 914 / 895 tok/s` | `651 / 911 / 1,143 tok/s` (best) | **`774 / 1,252 / 1,354 tok/s`** | **`+37%–+86%`** | **`+18.5%–+37.4%` across all 3 turns!** |
| **C16 `T=0.0` Burst Agg / TTFT** | `1,725.8` (`428 ms`) | `2,223–2,320` (`310–317 ms`) | **`2,888.3 tok/s` (`110.5 ms`)** 🏆 | **`+67.4%` (`3.87×` TTFT)** | **`+24.5%–+30.0%` (`2.80×` TTFT)** |
| **C16 `T=0.7` Burst Agg / TTFT** | `452.3` (`6,924 ms`) | **`2,285–2,288` (`190–195 ms`)** | `1,766.4` (`552 ms` back-to-back; `2,265` standalone) | **`3.91×` (`12.6×` TTFT)** | Basalt wins back-to-back `T=0.7` burst |

> **Honest summary**: Against `2026-12-09` **Basalt `main` (`cc674b3`, Batched DFlash2 CUDA Graphs)** and **Upstream SGLang `main` (`3517ced1`)**, **`Quasar v0.25.0`** (73/73 sequential SGLang patches — adding the **Qwen4/Qwen3.8 PLE Triton Fusion Trilogy `0066–0067`** (`#57318` 4→1 `norm-gate-norm` **`6.10×–8.26×`** Cold-L2 + `#57988/#57993` single-kernel decode/varlen/verify `short-conv` **`1.35×–2.67×`**, `cos=1.000000`, dynamic `H<=8192` Day-0 for `Qwen4 Flash-Next`), **SM120/SM121 QSA 4-Row Grouped `[16, 128]` MMA Verify MQA `0068`** (`#58030` + Quasar `rows_per_request % 4 == 0` covering BOTH NEXTN `W=4` & DFlash2 `B=4/8/12/16`, `max_err=0.00000` bit-exact, **`2.33×–5.15×`** at 128K!), **Early Draft Embed/LM-Head Sharing `0069`** (`#58053`, reclaiming **`+1.60 GB`** before KV sizing), **HiCache Non-Blocking Mamba Slot Parking `0070`** (`#51060`) + **`memlock` Refusal Circuit-Breaker** (Basalt `#2641`), **EAGLE Post-Verify Graph Key Bounds & Pool Presizing `0071`** (`#51057`), **SM120 MTP Private NVFP4 Marlin Draft `lm_head` `0072`** (`#58047` + `0005` FP8 compat, **`3.56×` smaller, `3.08×–3.38×` vs BF16 / `1.57×–1.64×` vs FP8**), and **Native Qwen4 Parallel Tool-Media Order Fix `0073`** (`#55562`)) sets new all-time records across both flagships: **`Qwen3.8 Flash-Next`** hits **`eval-kl 97.66%` Top-1 (`375/384`, `Mean Sym-KL 0.01491`, `6/6 PASS` — all-time highest!)**, **`+322 MiB` extra free VRAM (`1,537 MiB`)**, **`C1 +15.2%` (`TPOT 3.93 ms`)**, **`C2 418.4 tok/s` (`+27.2%` all-time record!)**, **`C8 TPOT 7.25 ms` (`932.4 tok/s`)**, **`C16 T=0.0 1,201.7 tok/s` (`TPOT 10.79 ms`, `ITL95 29.12 ms`)**, 16K Agent **`C4 T2/T3 447.9/482.6`**, **`C8 T2/T3 653.8/670.3`**, `5/5` PASS & `128K HIT`; **`Qwen4-35B-A3B`** sweeps 16K Multi-Agent records at **`C4 T1 477.8`**, **`C4 T2 986.3` (`TPOT 2.93 ms` — first sub-3 ms `C4`!)**, **`C8 T1 804.5` (first `>800` `C8` Cold!)**, **`C8 T2 1,407.9` (`TPOT 3.95 ms` — first sub-4 ms `C8`!)**, **`C8 T3 1,496.9 tok/s` (all-time record!)**, `C4 T=0.7 1,086.2`, `C8 ITL95 9.99 ms`, `C16 T=0.0 ITL95 14.49 ms`, `C16 T=0.7 2,342.3 (13.82 ms)`, and **`128K HIT 29,337.0 tok/s` (`4.356 s`)**. **Basalt `cc674b3`** retains wins in **cold startup (`~1 s` API / `~13 s` cold)** and **single-stream C1 `--kv int8` (`821 tok/s`)**. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete breakdown.

#### A. `Qwen4-35B-A3B-NVFP4` (`--profile qwen4-35b-1m | qwen4-35b-8m`, Native 1M Context, GPU-Resident FP8 PLE + 96K FR-Spec)

| Metric | Result | Engine Feature |
|---|---:|---|
| **Single-stream Decode (`T=0`, C1)** | **1,028.3 tok/s** math (**>1K C1!**) / **649.3 tok/s** coding (Adaptive DFlash2 `4,6,8` + CUDA Fusion + Ring) · **556–584 tok/s** (DMTP) · **439.3 tok/s** (NEXTN) | Dual-shape SM120 `qf_moe<2048,512,8>` + FP8 HC fusion + Adaptive DFlash2 + `0028` CUDA conv-norm/lazy selector (`#55399`) + `0.18 GB` Ring |
| **Multi-agent Decode (`T=0`, C4 / C8 / C12 / C16)** | **Adaptive DFlash2 Ring C16 `2,888.3 tok/s`** (`v0.19.11` all-time record, `110.5 ms` TTFT, `8M` KV!) · **NEXTN `1,246 / 1,719 / 2,207 / 2,646 tok/s`** | AOT `ZenMoE-SM120` + SM120 FP4 TC `qf_moe_tc` + `0032` Mamba Prompt-End Ckpt + `0033` Fused QSA Gate + CLOCK-2 FR-Spec |
| **Sampled Decode (`T=0.7`, C4 / C8 / C16 / C32)** | **1,139 / 1,712 / 2,339 tok/s** (DFlash2+B12x) · **C32 `2,054 tok/s`** · NEXTN C16 **2,499 tok/s** | Upstream `3f85a4d3` + PR `#55220` + FlashInfer `0.7.6.post1` + default SM12x B12x NVFP4 MoE (`0023`) |
| **Multimodal VL & Anthropic Thinking** | **5/5 PASS** (`vl_red_blue_png: R=red B=blue`, `0.103–0.200 s` / Turn-2 `500`) | Auto-wired `tokenizer-compat/chat_template.jinja` + native Anthropic `/v1/messages` |
| **36K / 146K / 246K / 386K / 1.01M Cold Needle** | **31,071** (`31,456` FP8-PV, **`+36%`**) / **27,809–29,015** / **27,980–28,358** / **29,114** (`13.26 s`) / **18,405 tok/s** (`1.01M HIT`) | SM120 in-place FP4-pool tile-union QSA prefill (`0029`, `#55960`) + default B12x (`0023`) + `0025` UAF fix |
| **L2 Host-RAM & Pure L3 NVMe `fast_file` Restore (146K)** | **L2 DRAM `0.431 s` (`338.9K tok/s`, `12.1×`)** · **Pure L3 NVMe cold restart `0.898 s` (`162.6K tok/s`, `99.97%` hit, `5.8×`)** | `MHATokenToKVPoolFP4Host` (`0017`) + `HiCacheFastFile` Mamba+PLE fallback (`0026`) + `libssl-dev` native hash |
| **KV Pool & VRAM Margin (1× 96 GB)** | **8.0M GPU NVFP4 tokens + DFlash2 (`19.4 GiB` free!)** (`0.18 GB` Draft KV Ring vs `38.2 GB` unringed!) | Storage-only `QSANVFP4KVCacheMethod` + auto `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` (`trtllm_mha`), 0 errors |

#### B. `Qwen3.8 Flash-Next 524K NVFP4` (`--profile qwen38-512k`, Served as `qwen38-flash-next`, YaRN ×2, Host-Offloaded PLE)

| Metric | Result | Engine Feature |
|---|---:|---|
| **Single-stream Decode (`T=0`, C1)** | **534.9 tok/s** coding (**`+27.7%`**) / **671.6 tok/s** JSON (**`1.49 ms` TPOT** on 85B!) · **343.1 tok/s** (NEXTN) | Fused `G1+SwiGLU+Quant2` `qf_moe_tc` (48L) + `0030`/`0031` 25L+`fc` Draft FP8 + Dynamic FR-Spec (`99,328`) + cold-L2 `H=2560` `wide_gemm` |
| **Multi-agent Decode (`T=0` & `T=0.7`, C4 / C8 / C16)** | **DFlash2 Ring C16 (`v0.19.9`): C4 `546.4` (`+15%`) · C8 `778.9` (`766.9` `T=0.7`) · C16 `1,177.4` (`ITL95 31.5 ms`!) / `1,096.5 tok/s` (`T=0.7`)** · NEXTN C16 **1,770 tok/s** (long) | Full `mamba=64` + `max_running=16` on 1× 96 GB (`quasar switch qwen38-dflash`) + `M=96/128` `wide_gemm` buckets + `quasar tune-gemm` |
| **184K / 471K / 480K Cold Needle Retrieval** | **`v0.19.11`: 184K `15,392 tok/s` (`11.95 s`, `+28.3%`!) / 471K `14,686 tok/s` (`32.11 s`, `+28.8%`!)** · Agent `C4` T1 `-32.7%` (`1,518 ms`) | AOT `ZenMoE-SM120` in-place NVFP4 SwiGLU (`E=512, K=10, H=2560, I=640`) + `chunk=4096` + `0032` + `0033` + 524K YaRN ×2 |
| **Multimodal VL & Anthropic Multi-Turn Thinking** | **5/5 PASS** (`vl_red_blue_png: R=Red B=Blue`, `0.114–0.197 s` / Turn-2 `500`) | Hardened dual-color VL gate + native Anthropic thinking (`#52560`) |
| **KV Pool & Stability (524K YaRN, 1× 96 GB)** | **1,700,000 NVFP4 tokens** (`C16` DFlash2 Ring, `mamba=64`, **`3.09 GiB` free**) · **2,000,000–2,147,200** (`C8` Ring, `mamba=32`, **`4.19 GB` avail**) | `--ple-offload-token-embedding` (`#48252`) + `0.38–0.71 GB` DFlash2 Ring (`0027`) + `0030`/`0031` Draft FP8, 0 errors |

## Architecture & Repository Layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/HARDWARE.md](docs/HARDWARE.md), [docs/COLAB.md](docs/COLAB.md), [docs/CLOUD_DEPLOY.md](docs/CLOUD_DEPLOY.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/ROADMAP.md](docs/ROADMAP.md), and [docs/PORTING_MATRIX.md](docs/PORTING_MATRIX.md).

```text
quasar/
├── quasar/csrc/          # SM12x CUDA: qf_moe.cu, qf_moe_tc.cu, mc_topk.cuh, build.py
├── quasar/kernels/       # Triton/Python: qsa_fp4_sparse_decode, hc_mix2_triton (boundary fusion), nvfp4_kv, sm120_online_fp8, wide_gemm, hc_mix_prefill
├── quasar/runtime/       # Native SGLang hooks, hardware.py, bench.py (true SSE streaming), card.py, connect.py, top.py, switch.py, `quasar` CLI (`info|doctor|run|serve|switch|connect|top|bench|card|build-kernels`)
├── patches/sglang/       # 43 git-apply-verified sequential patches (0001–0043) on upstream sgl-project/sglang@3f85a4d3
├── docker/Dockerfile     # Standalone CUDA 13.0.3 + PyTorch 2.14.1 + FlashInfer 0.7.6.post1 + SGLang + Quasar (sm_120a+sm_121a fatbin)
├── docker-compose.yml    # 1-command Quasar (ghcr.io/lesilva/quasar:latest) + Open WebUI production stack
├── .github/workflows/    # ci.yml (static + 29-patch verification) & release.yml (automated GHCR + prebuilt SM12x .so publishing)
├── notebooks/            # Quasar_Colab_G4.ipynb — 1-click Google Colab G4 (RTX PRO 6000 96 GB) deployment
├── scripts/              # install-native.sh (zero-Docker Colab/GB10/bare-metal), build-image.sh, serve.sh, serve-pro6000.sh, build-frspec-map.py, verify-quasar.py
├── docs/                 # ARCHITECTURE.md, HARDWARE.md, COLAB.md, CLOUD_DEPLOY.md, BENCHMARKS.md, ROADMAP.md, PORTING_MATRIX.md
└── tests/                # Static, Colab notebook AST, cross-arch SM121/SM100/SM90, generic/BF16/FP8 profiles, true-SSE bench & 29-patch CI tests
```

## Quick Start

### Option A: 1-Click Cloud Deploy on Google Colab G4 (`RTX PRO 6000 96 GB`) — No Local GPU or Docker Needed

Have **Google AI Pro** or **Google AI Ultra** Colab compute units? Click the badge above (or see [docs/COLAB.md](docs/COLAB.md)) to launch **Quasar** on a **96 GB RTX PRO 6000 (~177 GB RAM)** in ~3 minutes with a secured OpenAI/Anthropic API endpoint!

### Option B: Zero-Docker Native Install + 1-Command `quasar run` (Colab / RunPod / Vast.ai / Bare-Metal Ubuntu)

```bash
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
quasar doctor
quasar run qwen4-35b-8m-dflash  # 8.0M NVFP4 KV + 0.18 GB DFlash2 Ring (1,028 tok/s C1 on PRO 6000!)
# Or with 1-flag L3 NVMe prefix persistence (0.898 s 146K cold restore across restarts):
quasar run qwen4-35b-dflash --hicache-nvme /mnt/nvme/quasar-hicache

# Connect Claude Code, Cursor, Cline, or Open WebUI in 1 command (local or Colab tunnel!)
quasar connect claude-code --url http://127.0.0.1:30000

# Live terminal telemetry dashboard & true SSE streaming benchmark
quasar top
quasar bench --suite long --out bench.json --card bench.svg --power-w 350 --kv-pool "8.0M NVFP4"
```

### Option C: Zero-Build Prebuilt GHCR Docker (`ghcr.io/lesilva/quasar:latest`) & `quasar switch`

```bash
# Quickest full UI stack — pulls prebuilt GHCR image (zero local build!) + Open WebUI :8080
QUASAR_MODEL_DIR=/path/to/qwen4-35b-a3b-nvfp4 docker compose up -d

# Or hot-switch your active Docker container between Qwen3.8, Adaptive DFlash2, DMTP, and 8M KV in 1 command:
quasar switch qwen4-35b-dflash --model-dir /models/qwen4-35b-a3b-nvfp4 --draft-dir /models/qwen4-35b-a3b-dflash2
quasar switch qwen38           --model-dir /models/qwen38-nvfp4
```

```bash
# Or build locally if customizing kernels/patches:
./scripts/build-image.sh

# Check detected GPU(s) & recommended settings (supports PRO 6000 / PRO 6000D / PRO 5000 / RTX 5090 / GB10 / --tp N)
docker run --rm --gpus all ghcr.io/lesilva/quasar:latest doctor
docker run --rm ghcr.io/lesilva/quasar:latest doctor --gpu-tier 84g          # simulate RTX PRO 6000D 84 GB

# 3. Switch models & hardware tiers at deploy time via ./scripts/serve.sh (or serve-pro6000.sh)
./scripts/serve.sh --model qwen38       --model-dir /path/to/qwen38-nvfp4                   # served as qwen38-flash-next (1.71M KV on 96G / ~850K on 84G PRO 6000D)
./scripts/serve.sh --model qwen38       --tp 2 --gpus all --model-dir /path/to/qwen38-nvfp4 # multi-GPU TP=2 (2x PRO 5000 / 2x PRO 6000D)
./scripts/serve.sh --model qwen4-35b    --model-dir /path/to/qwen4-35b-a3b-nvfp4
./scripts/serve.sh --model qwen4-35b-8m --model-dir /path/to/qwen4-35b-a3b-nvfp4            # 8,000,000 NVFP4 KV tokens!
./scripts/serve.sh --model auto         --model-dir /path/to/any-qwen-checkpoint

# Or directly via `quasar serve --profile auto|generic|qwen38|qwen4-35b|qwen4-35b-8m` (plus optional `--hicache-nvme` for L3 NVMe persistence)
docker run --gpus device=0 ... ghcr.io/lesilva/quasar:latest serve --profile qwen38 --model-path /models/nvfp4
docker run --gpus device=0 ... ghcr.io/lesilva/quasar:latest serve --profile qwen4-35b --hicache-nvme /hicache-nvme --model-path /models/nvfp4

# 4. Run the built-in zero-dependency benchmark, A/B gate, and SVG scorecard generator against any live Quasar server
quasar bench --url http://127.0.0.1:30000 --model auto --suite long --out current.json --card bench.svg --compare baseline.json

# 5. Build a model-aligned 96K FR-Spec hot-vocab token map (.pt)
python3 scripts/build-frspec-map.py --base-map mixed-96k.pt --tokenizer-config /models/qwen4/tokenizer_config.json --out qwen4-mixed-96k.pt

# 6. Verify repo, CLI profiles, and upstream patch integrity locally
python3 tests/test_quasar_repo.py
```

## Releases & Production Status

- **v0.19.7 (Current — DFlash2 5-Layer SM120 Online Rowwise-FP8 `0030`, Cold-L2 `DP4A T<=12` Fix, Community UX & `2,394 tok/s` C16)**:
  - **SM120 Online Rowwise-FP8 for DFlash2 Draft Backbone (`0030` + `sm120_online_fp8.py` + `wide_gemm.py`)**: Quantizes eligible BF16 dense linears in `DFlashDraftModel.layers` (excluding `qkv_proj` so fused context-KV slicing stays intact; `~675 MB → ~337 MB`) to SM120 online rowwise FP8 at load time with cold-L2-swept `wide_gemm` configs for `(2048,6144)`, `(2048,2048)`, and `(2048,10240)` (`1.17×–2.20×` faster across `M=8..64`, `0` runtime overhead on SM121/SM100/SM90).
  - **Cold-L2 `qf_moe` DP4A vs TC Crossover Fix (`moe.py`)**: Raised Qwen4-35B `TP=1` DP4A threshold from `T <= 5` → **`T <= 12`** (`tc_min_t = 13`) after 200 MB cold-L2 microbenchmarking proved DP4A beats TC by **`-0.408 ms` across 40 layers at `T=8`** (`75.8 us` vs `86.0 us`).
  - **Verified Live Gains on 1× RTX PRO 6000 (350 W, `8.0M` KV, `5/5` PASS, `0` errors)**: Slashed C1 `ITL p95` from `6.27 → 5.86 ms`, lifted `C4 T=0.0` `1,019 → 1,086 tok/s` (`+6.6%`), **`C16 T=0.0` to an all-time SSE record `2,394.3 tok/s`** (`+37.8%` vs latest Basalt `main`, `4.0×` lower TTFT), `C4 T=0.7` `845 → 893 tok/s` (`+5.7%`), `C8 T=0.7` `1,382 → 1,455 tok/s` (`+5.3%`), `C16 T=0.7` **`2,188.6 tok/s`** (`4.3×` lower TTFT), and freed `+170–340 MB` VRAM (`19.75 GB` free).
  - **Community PR #1 UX Upgrades**: Added live **`Mamba Slots`** utilization bar (`sglang:mamba_used_tokens` / `mamba_available_tokens` / `mamba_usage`) to `quasar top`, `--restart <policy>` override to `quasar switch`, and dynamic version tagging to `scripts/build-image.sh`; merged community RTX PRO 5000 48 GB (`48g` tier) scorecard (#1).
- **v0.19.6 (`0.18 GB` DFlash2 Ring + L3 NVMe HiCache Coexistence, 1M SM120 FP4 QSA Prefill & `24.2 s` Warm Startup)**:
  - **DFlash2 `0.18 GB` Draft KV Ring + L3 NVMe `fast_file` HiCache Coexistence (`cli.py`)**: Removed the mutual exclusion between `--hicache-nvme` / `--hicache-size` and the `0.18 GB` DFlash2 Draft KV Ring (upstream `dflash_worker_v2` + `dflash_draft_ring.record_floors` handle prefix-hit boundaries cleanly). Live-verified across a full container cold restart on 1× RTX PRO 6000 (`8.0M` GPU NVFP4 KV + `20.20 GB` free VRAM + `17.96 GB` L2 DRAM + L3 NVMe `fast_file`): `128K` L1/L2 hit in `0.213 s` (`99.96%` cached, `452.4 tok/s`), and post-restart L3 NVMe restore answering the exact needle at **`464.3 tok/s`** DFlash2 decode (`0` errors).
  - **1M SM120 In-Place FP4 Tile-Union QSA Prefill (`0029`)**: Raised `MAX_CONTEXT_TOKENS` from `262,144` → **`1,048,576`** (configurable via `QUASAR_QSA_FP4_PREFILL_MAX_CTX`). Live-verified on two diverse non-repetitive **438K-token** needles (`cached=0`, `depth=50%`) with **100% HIT** at **`25,344.4 tok/s`** steady-state prefill (`TTFT=17.283 s`, `TPOT=3.42 ms` @ 438K context, `0` errors).
  - **`3.6×–5.1×` Faster Warm Restarts (`cli.py` + `switch.py`)**: Auto-wires `SGLANG_CACHE_DIR`, `TRITON_CACHE_DIR`, `TILELANG_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, and `TORCH_EXTENSIONS_DIR` under `XDG_CACHE_HOME` and streamlines decode CUDA graph buckets to `[1,2,4,6,8,12,16]`. Slashes `Qwen4-35B` (`8.0M` KV + Adaptive DFlash2) startup from `~124 s` down to **`24.19 s` engine init** (`cuda_graph`: `18.51 s → 3.01 s`, **`6.1×` faster**) and **`44 s` full `docker restart` + `/health`** (`~34 s` clean start) with `19.58 GB` free VRAM.
- **v0.19.5 (Generalized Arbitrary-Shape SM120 FP4 TC MoE + `TP > 1` Unlock & DFlash2 Step Tuning)**:
  - **Generalized SM120 FP4 Tensor-Core MoE (`qf_moe_tc.cu`, `bind.cpp`, `moe.py`, `0001`)**: Replaced hardcoded `(2560,640,10)` / `(2048,512,8)` templates and the `TP=1` gate with a general runtime-parameterized SM120 FP4 TC MoE kernel supporting arbitrary `H % 128 == 0`, `I % 64 == 0` (including `k % 128 == 64` single-`k64` MMA tail for `TP=2/4/8` shards), `1 <= top_k <= 32`, `1 <= E <= 1024`, and multi-GPU `TP > 1`. Verified **100.0% bit-exact (`cos=1.000000, relL2=0.00000`)** vs FlashInfer CUTLASS across 8 diverse shapes (`TP=1/2/4/8`, `E=128..1024`, `K=8..16`) at **`1.31×–4.47×` kernel speedup** (`26.2 us` vs `103.9 us` = **`3.97×`** on `Qwen3.8 TP=2`; `16.9 us` vs `75.6 us` = **`4.47×`** on `E=1024, K=16, TP=2`).
  - **Smart `qf_moe_tc` Thresholds, DFlash2 Runtime Opts & Nested Quant Detection**: Lowered Qwen4 TC MoE switch to `T >= 6` (`T >= 1` for Qwen3.8 & generic/`TP>1` shapes), wired SGLang DFlash2 commit-metadata / L2-prefetch / batched-small-copy / freeze-env-reads flags (`itl_p50` `~6.00 → 5.74–5.88 ms`, C16 ITL p95 `14.60 ms`), and fixed `detect_quantization()` for nested ModelOpt `quantized_layers` configs.
- **v0.19.4 (P0 Cross-Arch Hardening `SM121/SM100/SM90`, Generic Model Support, Dead-Code Purge & True-SSE Three-Way Blind Benchmark)**:
  - **Cross-Architecture Startup Crash Fix**: Fixed `sm120_online_fp8.py`, `0005`, `Dockerfile`, `hardware.py` (`is_sm120` vs `is_sm12x`), and `cli.py` so SM120-only online rowwise-FP8/W8A16 kernels never crash DGX Spark (`sm_121`), B200 (`sm_100`), or H100 (`sm_90`) on startup.
  - **Generic Model & Quantization Auto-Detection**: Added `generic` (Llama / DeepSeek / Gemma / Qwen3 / BF16 / FP8) and `qwen4-generic` (arbitrary future Qwen4 dimensions) profiles plus `detect_quantization()` (`--quantization auto|none|fp8|modelopt_fp4|compressed-tensors`).
  - **Focused Engine Cleanup**: Removed experimental `quasar ui` and 7 zero-reference dead files (`block_verify.py`, `gdn_prep.py`, `qf_gemv.cu`, `boot/sitecustomize.py`, `runtime/qfuse/*`), added missing `libssl-dev` to `scripts/install-native.sh`, and documented `optional-dependencies` in `pyproject.toml`.
  - **True SSE Streaming `quasar bench` & Same-GPU Three-Way Blind Head-to-Head ([docs/BENCHMARKS.md](docs/BENCHMARKS.md))**: Rewrote `bench.py` for genuine SSE TTFT / TPOT p50 / ITL p95·p99 / pure decode tok/s and diverse non-repetitive haystacks; live-verified on 1× RTX PRO 6000 (350 W, `Qwen4-35B-A3B` NVFP4 + DFlash2 `bs=8`): **Quasar beats Stock SGLang by `+31%` to `+58%` across every metric**, and beats **Basalt `v0.7.1` by `+10%` to `+33%` at multi-agent concurrency (`C4–C16`) with `2.6×–5.3×` lower TTFT**, `+3.4%–+6.3%` faster 60.5K/244K non-repetitive prefill, and `8.0M` GPU NVFP4 KV (while Basalt leads single-stream C1 `691.4` vs `512.8 tok/s` and cold boot `~16 s` vs `~124 s`).
- **v0.19.3 (1-Flag `--hicache-nvme` & Mid-VRAM DFlash2 Ring Unlock)**:
  - **1-Flag L3 NVMe Persistence (`--hicache-nvme <dir>`)**: First-class CLI option across `quasar serve`, `quasar run`, and `quasar switch` (auto-mounts `/hicache-nvme` in Docker, wires `fast_file` + `write_through` + `20 GB` default L2 DRAM, and cleanly disables Draft KV Ring when HiCache owns draft KV).
  - **Mid-VRAM DFlash2 Ring Unlock (`RTX 5090 32 GB`, `PRO 5000 48/72 GB`, `PRO 6000D 84 GB`, `Colab G4`)**: Unlocks full `block_size=8` `0.18 GB` DFlash2 Draft KV Ring across all Qwen4 tiers in `hardware.py`, adds `qwen4-35b-8m-dflash` & `qwen38-dflash` presets, and updates [notebooks/Quasar_Colab_G4.ipynb](notebooks/Quasar_Colab_G4.ipynb) to default to `8.0M` KV + Adaptive DFlash2 Ring.
- **v0.19.2 (First `1,028 tok/s` Single-Stream Decode & SM120 In-Place FP4 Tile-Union QSA Prefill `+36%`)**:
  - **DFlash2 CUDA Fused Grouped-Conv + Add-RMSNorm & Lazy Candidate Selector (`0028`, Upstream PR `#55399`)**: Breaks the **`1,000 tok/s` single-stream barrier** on 1× RTX PRO 6000 (350 W, 0 errors): **Qwen4-35B `8.0M` NVFP4 KV + Adaptive DFlash2 Ring** hits **`1,028.3 tok/s`** C1 math (`+9.4%` vs `v0.19.1`) and **`649.3 tok/s`** C1 coding; **Qwen3.8-Flash-Next (85B-A10B)** lifts C1 math to **`399.2 tok/s` (`+16.8%`)**, C1 coding to **`419.0 tok/s`**, and `T=0.7` C8 to **`704.8 tok/s` (`+15.3%`)**.
  - **SM120/SM121 In-Place FP4-Pool Tile-Union QSA Sparse Prefill (`0029`, Upstream PR `#55960`)**: Reads Quasar's packed NVFP4 KV pool directly via native SM120 block-scaled FP4 Tensor Cores with cached per-layer global scales (zero per-layer GPU-CPU sync). Apples-to-apples A/B on Qwen4-35B (`8.0M` NVFP4 KV): **36K `23,092 → 31,071 tok/s` (`+34.5%`, `31,456` FP8-PV `+36.2%`)**, **146K `25,987 → 27,809 tok/s` (`+7.0%`, `28,201` FP8-PV `+8.5%`)**, **246K `26,239 → 27,980 tok/s` (`+6.6%`, `28,358` FP8-PV `+8.1%`)**, 100% needle HITs (36K/146K/246K/435K), `Exact-V` lossless default (`SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV=1` opt-in).
- **v0.19.1 (DFlash2 Draft KV Ring `940 tok/s` & `8M` KV, Qwen3.8 `2.15M` KV & `411 tok/s`, B12x Default for Qwen3.8+SM121, DFlash Aux Graph UAF Fix & Sub-Second L3 NVMe `fast_file` HiCache)**:
  - **Auto DFlash2 Draft KV Ring + `trtllm_mha` (`0027` + `cli.py`)**: Shrinks DFlash2 draft KV from `12–38 GB` down to **`0.18 GB` (Qwen4) / `0.38 GB` (Qwen3.8)** (`~200×` reduction!). Live-verified on 1× RTX PRO 6000 (350 W, 0 errors): **Qwen4-35B `8.0M` NVFP4 KV + Adaptive DFlash2** hits **`940.0 tok/s`** C1 math thinking (`+25%`), **`2,621.9 tok/s`** `T=0` C16, `146K` **`29,015 tok/s`**, `435K` **`27,349 tok/s`** with **`19.6 GiB` free VRAM**; **Qwen3.8 (85B-A10B)** hits **`2,147,200` (`2.15M`) NVFP4 KV** (`+25.3%`) + **`411.4 tok/s`** C1 coding (`+20%`) + **`14,014 tok/s`** 146K needle.
  - **Generalized SM12x B12x NVFP4 Prefill MoE Default ON (`0023`, `min_tokens=256`)**: Extended with zero-copy MMA scale views to Qwen3.8 (`E=512, top_k=10, H=2560, I=640`) and SM121 (`GB10`), plus verified Qwen3.8 NextN **`2,079,744` (`2.08M`) KV** (`mamba=32, mem=0.972`) and Qwen4 `579K` needle HIT (`24,847 tok/s` @ `chunk=4096`).
  - **Critical DFlash Aux CUDA Graph UAF Bugfix (`0025`)**: Pre-sizes and freezes `FusedKVMaterializeHelper` workspace pointers before `DFlashAuxGraphRunner.capture()`, eliminating `CUDA_ERROR_ILLEGAL_ADDRESS` on `cuGraphLaunch` during long-context DFlash2 decode.
  - **Sub-Second L3 NVMe `fast_file` HiCache (`0026` + `libssl-dev` in `Dockerfile`)**: Fixes Mamba+PLE hybrid pool direct-IO probe fallback; live-verified on PCIe Gen5 NVMe with **`146K` L2 DRAM `0.431 s` (`338.9K tok/s`)** and **pure L3 NVMe cold restore across container restart in `0.898 s` (`162.6K tok/s`, `99.97%` cache hit, `0` errors)**.
- **v0.19.0 (SM120 B12x NVFP4 Prefill MoE `29.1K tok/s`, MXFP8 PLE Compressed-Tensors, `quasar doctor --share` & Zero-Build GHCR Cloud Templates)**:
  - **FlashInfer B12x NVFP4 W4A4 Prefill MoE (`0023`, Upstream PR `#55522`, `--b12x-moe-min-tokens 256`)**: Captured directly inside Quasar's `[2048]` breakable prefill CUDA graph (`+0.04 GB`, `21.4 GiB` free VRAM, 0 errors). Live-verified on 1× RTX PRO 6000 (350 W): pushes **386K cold needle prefill to `29,114 tok/s` (`13.26 s`, `+30.1%` vs `22.4K`)**, C1 coding to **`640.7 tok/s`**, `T=0.7` C16 to **`2,338.8 tok/s` (`+27.6%`)**, and **5/5 PASS** (`vl_red_blue_png: R=red B=blue`, `0.200 s`). Opt-in default `0` matching upstream.
  - **Compressed-Tensors MXFP8 PLE Table Support (`0024`, Upstream PR `#47882`)**: Adds `Qwen4ExpMxfp8Embedding` (FP8 E4M3 + group-32 E8M0 scales) unlocking community `compressed-tensors` Qwen4 checkpoints alongside ModelOpt.
  - **`quasar doctor --share` & Benign Needle Gate**: Generates anonymized Markdown diagnostic reports (no hostnames/IPs/paths/API keys) for instant GitHub Issue triage, and hardens `quasar bench` needle phrasing against false-positive safety refusals.
  - **Zero-Build GHCR Cloud Templates, Embedded SVG Scorecards & Registry Build Cache**: Upgraded [docs/CLOUD_DEPLOY.md](docs/CLOUD_DEPLOY.md) (RunPod & Vast.ai pull `ghcr.io/lesilva/quasar:latest` directly, ~20 s boot), embedded verified dark-mode SVG scorecards in READMEs, and switched `.github/workflows/release.yml` to GHCR registry cache.
- **v0.18.0 (Automated GHCR Prebuilt Images, Dual-Arch `sm_120a+sm_121a` Fatbin, HiCache JIT Prewarm, SM121 KDA Fallback & `quasar switch`)**:
  - **Automated GHCR & Prebuilt Binary Release Pipeline (`.github/workflows/release.yml`)**: Automatically builds and publishes **`ghcr.io/lesilva/quasar:latest`** (and versioned tags) with dual-arch **`sm_120a+sm_121a`** AOT `qfuse_ext.so` fatbin, extracts and uploads SHA256-verified `.so` assets to GitHub Releases, and updates `docker-compose.yml` to pull directly from GHCR with zero local Docker build!
  - **HiCache Background JIT Prewarm (`0021`, Upstream PR `#55212`)**: Compiles the HiCache TMA transfer kernel in a background thread during weight load (`SGLANG_HICACHE_JIT_PREWARM=1` default ON), removing ~8–9 s cold HiCache JIT latency from the critical startup path.
  - **SM121 (`DGX Spark / GB10`) QSA KDA Varlen Fallback (`0022`, Upstream PR `#55679`) + Multi-Arch Native Installer**: Safely falls back from `qwen38_qsa_sm121_varlen` when shapes aren't KDA-supported (unblocking `Qwen4-35B-A3B` 8:1 GQA on GB10/SM121), while `scripts/install-native.sh` now supports `sm12x` fatbin downloads on `x86_64` and auto-builds `QUASAR_CUDA_ARCHS=12.1a` on `aarch64` (DGX Spark).
  - **1-Command Live Container Switcher (`quasar switch`)**: Hot-swaps `quasar-active` between `qwen38`, `qwen4-35b`, `qwen4-35b-dflash`, `qwen4-35b-dmtp`, and `qwen4-35b-8m`, waits for `/health`, and prints the exact `quasar connect claude-code` command.
- **v0.17.0 (Speculative Decoding 2.0: Adaptive DFlash2 `751 tok/s` & DMTP, Auto-Wired Qwen4-35B 5/5 VL, Multi-Cloud Templates & Leaderboard)**:
  - **Adaptive DFlash2 Verify Widths (`0019`, Upstream PR `#55442`, `--adaptive-verify-widths 4,6,8`)**: Opt-in, training-free, distribution-lossless (`TVD=0`) uniform adaptive verify widths with pre-captured multi-width CUDA graphs (`K ∈ {4,6,8}`). Live-verified on 1× RTX PRO 6000 (350 W, 0 errors): lifts DFlash2 `T=0` C16 to **`2,546.5 tok/s` (`+14.9%` vs static `B=8`, `wall 1.608 s`)**, hits **`637.8 tok/s`** C1 coding and **`751.2 tok/s`** C1 math thinking (`accept_len=5.08`), `128K` needle HIT at **`24,405 tok/s` (`5.25 s`)**, `4.0M` NVFP4 KV, `21.8 GiB` free VRAM.
  - **DMTP (`0020`, Upstream PR `#55468`, `Native MTP T1 + Dual-Anchor DFlash2`)**: First-class `DMTPWorkerV2` support (`quasar run qwen4-35b-dmtp`) for `Piggy12/Qwen4-35B-A3B-dmtp` with `3f85a4d3` `draft_model_scope()` / `ModelRole` linear-attention scoping and slot-0 selector staging. Live-verified (0 errors): **`556.3 tok/s`** C1 coding / **`583.9 tok/s`** C1 math thinking, `T=0.7` C16 **`1,955.8 tok/s`**, `3.26M` NVFP4 KV (`5.1 GiB` free VRAM), `128K` needle HIT (`18,790 tok/s`).
  - **Auto-Wired Qwen4-35B Multimodal Vision Chat Template**: `quasar serve` automatically resolves `<model_path>/tokenizer-compat/chat_template.jinja` when root `chat_template.jinja` is absent — unlocking **5/5 PASS** including dual-color `vl_red_blue_png: R=red B=blue` (`0.262 s`) on official `RadixArk/Qwen4-35B-A3B-NVFP4`.
  - **Multi-Cloud Deployment Matrix & Community Leaderboard**: Added [docs/CLOUD_DEPLOY.md](docs/CLOUD_DEPLOY.md) (Colab G4, RunPod, Vast.ai templates), [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (community hardware scorecard leaderboard), and updated [notebooks/Quasar_Colab_G4.ipynb](notebooks/Quasar_Colab_G4.ipynb) with Adaptive DFlash2 (`4,6,8`) and DMTP presets.
- **v0.16.0 (Ollama-Style `quasar run`, `quasar connect claude-code`, Shareable SVG Scorecards, `quasar top`, Fast Cold-Disk Startup & Bilingual Docs)**:
  - **Fast Cold-Disk Startup (`0018` patch, Upstream PR `#55317`)**: Adds 8-thread background local safetensors page-cache warmup (`checkpoint_warmup.py`), selective MTP draft shard filtering (`checkpoint_weight_filter`), O(1) dictionary expert-name matching in `qwen4_exp.py`, and 4 MiB chunked Marlin FP4 scale permutation (`marlin_utils_fp4.py`), slashing cold-disk weight-load time by **2–3×** on Colab G4 and local NVMe workstations.
  - **1-Command UX (`quasar run <preset>` & `quasar connect <client>`)**: `quasar run qwen4-35b-dflash | qwen4-35b-8m | qwen38 | org/repo` automatically downloads weights/drafts, auto-sizes VRAM via `hardware.py`, enables Prometheus metrics, and launches serving; `quasar connect claude-code|cursor|cline|open-webui|openai|anthropic` prints or launches (`--exec`) ready-to-use configs for both local servers and authenticated Colab tunnels.
  - **Shareable Benchmark Scorecards (`quasar bench --card bench.svg` & `quasar card`) + Live `quasar top` Dashboard**: Zero-dependency dark-mode SVG/Markdown scorecards for sharing GPU throughput & long-context needle results on X / `r/LocalLLaMA` / GitHub, plus a live ANSI terminal monitor (`quasar top`) showing decode tok/s sparkline, spec accept length, NVFP4 KV utilization, and GPU power/temp/VRAM.
  - **1-Command `docker-compose.yml` (`Quasar + Open WebUI`) & Bilingual [README.zh-CN.md](README.zh-CN.md)**: Turnkey local chat UI stack and full Chinese documentation for the RTX PRO 6000D / 5090D / Colab AI Ultra community.
- **v0.15.0 (1-Click Google Colab G4 `RTX PRO 6000` Deploy, Zero-Docker Native Installer & Prebuilt SM120 Kernel Binary)**:
  - **1-Click Google Colab G4 Notebook ([notebooks/Quasar_Colab_G4.ipynb](notebooks/Quasar_Colab_G4.ipynb), [docs/COLAB.md](docs/COLAB.md))**: Brings Quasar to Google AI Pro / AI Ultra users on **Colab G4 (`RTX PRO 6000 96 GB`, ~177 GB RAM, ~235 GB SSD, CUDA 13.0)** with interactive dropdowns for `Qwen4-35B` (`DFlash2` / `NEXTN` / `8M KV`) & `Qwen3.8-524K`, optional `32–64 GB` Host-RAM NVFP4 HiCache, optional Google Drive autotune cache persistence, and an authenticated Cloudflare Quick Tunnel / ngrok endpoint (auto-generated `sk-quasar-...` Bearer key).
  - **Zero-Docker Native Installer ([scripts/install-native.sh](scripts/install-native.sh)) + Prebuilt SM120 Release Asset**: Installs isolated Python 3.12 + `PyTorch 2.14.1+cu130` + `FlashInfer 0.7.6.post1` + patched SGLang + Quasar on Colab, RunPod, Vast.ai, or bare-metal Ubuntu in ~2–3 min, downloading SHA256-verified prebuilt `qfuse_ext-v0.15.0-sm120a-cp312-torch2141-cu130-linux_x86_64.so` in 0.5 s (zero `nvcc` wait, automatic CUTLASS fallback on non-SM120 GPUs).
  - **Native Runtime Auto-Env & `--api-key` Support (`quasar/runtime/cli.py`, `bench.py`)**: `quasar serve` now auto-populates all SM12x production feature flags, `nvidia/cu13/lib` `LD_LIBRARY_PATH`, and `nvcc >= 12.8` JIT guards for bare-metal/Colab parity with Docker, plus first-class `--served-model-name`, `--api-key`, `--token-map` on `quasar serve` and `--api-key` on `quasar bench`.
- **v0.14.0 (Multi-GPU Auto-Sizing (`RTX PRO 6000D` / `PRO 5000` / `RTX 5090` / `--tp N`), `quasar doctor` & `qwen38-flash-next`)**:
  - **Hardware Auto-Discovery & Tier Sizing (`quasar/runtime/hardware.py`, `quasar doctor`, [docs/HARDWARE.md](docs/HARDWARE.md))**: Auto-detects live NVIDIA GPU SKU, VRAM, SM count, compute capability, UMA status, and `--tp N`, auto-tuning PLE/token-embed offload, Mamba slots, concurrency, and `mem_fraction_static` across **RTX PRO 6000 (96 GB)**, **RTX PRO 6000D (84 GB, 156 SMs)**, **RTX PRO 5000 (72/48 GB)**, **RTX 5090 (32 GB)**, **GB10 (128 GB UMA)**, and multi-GPU TP=2/4/8.
  - **SM12x Multi-Arch Build & TP Portability**: `quasar/csrc/build.py` supports `QUASAR_CUDA_ARCHS` (e.g. `12.0a` or `12.0a;12.1a` fatbin) while preserving the mandatory `sm_120a`/`sm_121a` suffix for FP4 block-scaled MMA; `quasar/runtime/moe.py` and `hc_mix2_triton.py` cleanly gate on SM12x and `tp_size == 1` with automatic fallback on TP>1 or SM90/SM100.
  - **Unified `scripts/serve.sh` + Model ID Rename (`qwen38-exl3-ple8` → `qwen38-flash-next`)**: Standardized exposed Qwen3.8 served model ID to `qwen38-flash-next` (live-verified on `:30000`: `1,714,240` NVFP4 KV tokens, `quasar bench --suite long` **ALL GATES PASSED** with `vl_red_blue_png: R=Red B=Blue`, 128K/386K 2/2 HIT, `T=0.7` C16 `1,438.4 tok/s`, `1,981 MiB` free VRAM, `0` errors).
- **v0.13.0 (Qwen3.8 1.71M GPU NVFP4 KV Pool + Full NVFP4 Draft KV + QSA/MTP Draft-Extend Opts + Host-RAM NVFP4 HiCache)**:
  - **Qwen3.8 GPU NVFP4 KV Pool Expanded to `1,714,240` Tokens (`+311,744` / `+22.2%`, `0015` patch `#48252` + `#48258` + NVFP4 draft KV `inherit`)**: Offloads Qwen3.8 BF16 `embed_tokens` (`1.184 GiB`) to pinned host memory (`--ple-offload-token-embedding`, bitwise identical, 0 speed loss), releases unused FlashInfer workspace (`384 MiB`), and inherits `nvfp4` for NEXTN draft KV (halving draft KV pool and slashing draft CUDA graph memory by **`-0.71 GB`** via Quasar SM120 zero-scratch in-place decode). Holds **3.27× full 524K contexts** simultaneously in VRAM with **`1,897 MiB` free VRAM even after 128K + 386K + 480K 3/3 needle HITs** (`480K: 40.35 s, 11,898 tok/s`), `5/5` functional gates (`vl_red_blue_png: R=Red B=Blue`), `T=0` C1 **`292.7 tok/s`** (`wall 0.98 s`), and `0` errors.
  - **QSA/MTP Selected-Row Draft-Extend & Split Prefill KV-Only (`0016` patch `#55533` + SM120 NVFP4 fixes)**: Runs QSA scoring/attention/MLP on `select_index` rows only during `DRAFT_EXTEND_V2`, fixes 3D reshape in `forward_kv_only()` for NVFP4 draft KV, and wires `rows` slicing into Quasar's in-place NVFP4 QSA decode kernel.
  - **Host-RAM L2 NVFP4 KV HiCache (`0017` patch `#55481` `MHATokenToKVPoolFP4Host`, `--hicache-size <GB>`)**: Verified live on `Qwen4-35B-A3B` NEXTN + `--hicache-size 32`: mounts **`4,303,488` extra L2 Host-RAM NVFP4 KV tokens** + 93 Mamba states (`173/180` write-through backups `< 5 ms`), **`40,845 MiB`** free VRAM (`+2.56 GiB`), `T=0` C1 **`439.3 tok/s`** / C3 **`1,017.6 tok/s`** (first >1,000 on NEXTN!), `128.6K` decode **`467.8 tok/s`**, `0` errors.
- **v0.12.0 (Quasar Rowwise-FP8 HC Boundary Fusion + SM120 CUDA Sparse GQA Prefill + `tiny_gemm` Router)**:
  - **Quasar Rowwise-FP8 HC Layer-Boundary Fusion (`hc_mix2_triton.py`, `hc_mix_wide.py`, `0013` patch)**: Fuses deferred `hc_combine` + per-branch RMSNorm + 4-way `inject` dots directly into K0 registers across **both** `Qwen3.8` (`H=2560, R=320`) and `Qwen4-35B` (`H=2048, R=256`) for all `M = 1..64` (zero extra kernel launch, zero atomics, deterministic, `cos=1.000000`, **1.17×–1.21× faster** across all shapes).
  - **SM120 Native CUDA Sparse GQA Prefill + Small-M MoE Router (`0014` patch, `#55377` + `#55496` subset)**: Adds bit-identical (`max_diff=0.000000`) warp-level `mma.m16n8k16` SM120 sparse GQA prefill (**1.51×–1.53× faster** than Triton at `L=2048..4096`) and `tiny_gemm_bf16` PDL router GEMM (`1 ≤ M ≤ 16`). Also hardens `quasar bench` VL gate to test both Red and Blue PNGs (`vl_red_blue_png`).
  - **Verified Live All-Time Records (1× RTX PRO 6000 96 GB, 350 W, 0 errors)**:
    - **`Qwen4-35B-A3B` (DFlash2 + NEXTN, 4M KV, 1M ctx)**: DFlash2 **`T=0` C1 `532.8 tok/s` (first >500!) / C3 `946.0` / C4 `1,297.8` (+13.9%) / C6 `1,646.8` (+16.9%)**, `T=0.7` **C3 `1,055.8` (first >1,000!) / C4 `1,201.5` / C8 `1,819.9` (+8.4%)**, 115K prefill `24,685 tok/s` (dec `480.7` +13.3%); NEXTN **`T=0` C1 warm `427.3` (+13.3%) / C3 `994.4` / C4 `1,245.5` (+8.9%) / C16 `2,646.2 tok/s` (`wall 1.67s`, +4.8%)**, `T=0.7` C16 `2,432.1`, `38,287 MiB` free VRAM.
    - **`Qwen3.8-524K` (Production, 1.40M KV)**: `quasar bench` `T=0` **C1 `236.9` (+7.8%) / C16 `1,302.0`**, `T=0.7` **C8 `1,015.3` (+6.1%)**; `ab_bench` `T=0` **C3 `675.9` (+4.9%) / C16 `1,685.3`**, `T=0.7` **C16 `1,589.3 tok/s` (85B all-time high!)**, 128K & 386K needle **2/2 HIT (`26.09s`, `14,797 tok/s`)**, `2,315 → 1,459 MiB` free VRAM, `healthy`.
- **v0.11.0 (GDN Linear-Attention Verify Wave + DFlash2 Pre-Captured Aux Graphs)**:
  - **GDN Linear-Attention Verify Wave (`0011` patch, `#55370` + `#55489` + `fb_view` fix)**: Enables SM120 bit-identical `BV=8` GDN verify tiling (`+24%` kernel speedup across all 75% linear-attention layers), CUDA target-verify conv (`gdn_verify_conv.cuh`), ReplaySSM tiled active-row commit, one-pass PLE verify conv, BF16 greedy draft logits, and batch-level `query_start_loc_i64` caching.
  - **DFlash2 Startup Pre-Captured Aux Graphs + Grammar Stream Flush (`0012` patch, `#55462` + `#55540`)**: Pre-captures all 9 DFlash2 draft-KV append CUDA graphs (`bs [1..16]`) at startup so `SGLANG_OPT_DFLASH_AUX_GRAPH=1` runs safely with zero lazy-capture graph-pool crashes, plus streams resolved speculative tokens at the grammar sampling barrier.
  - **Verified Live All-Time Records (1× RTX PRO 6000 96 GB, 350 W, 0 errors)**:
    - **`Qwen3.8-524K` (Production, 1.40M NVFP4 KV)**: `T=0` **C1 `319.8` (+5.6%) / C4 `810.0` (+9.3%) / C8 `1,243.5` (+9.6%) / C16 `1,770.0 tok/s` (+24.7% vs v0.9.0, first >1,700!)**, `T=0.7` **C3 `654.5` / C16 `1,575.5`**, **110K cold prefill `12,665 tok/s` (+18.1%)**, 128K & 386K needle **2/2 HIT**, `2,315 MiB` idle / `1,463 MiB` post-386K free VRAM, 5/5 `quasar bench` PASS.
    - **`Qwen4-35B-A3B` (NEXTN + DFlash2, 4M NVFP4 KV, 1M ctx)**: NEXTN `T=0` **C3 `939.9` / C12 `2,207.3` (+9.3%) / C16 `2,523.9 tok/s` (first >2,500!)**, `T=0.7` **C4 `1,113.9` (+14.0%) / C16 `2,498.9 tok/s` (+9.7%)**; DFlash2 (`AUX_GRAPH=1`, 0 errors) **`quasar bench` C1 `463.3`**, `T=0` **C2 `853.2` / C3 `901.8` (+15.3%) / C8 `1,770.9`**, `T=0.7` **C4 `1,173.5` (+19.8%) / C8 `1,678.8` (+9.8%) / C16 `2,226.0` (+9.3%)**, 115K cold prefill `24,436 tok/s` (dec `424.2` +26.1%).
- **v0.10.0 (8M NVFP4 KV Profile + Automated `quasar bench --compare` A/B Gate)**:
  - **`--profile qwen4-35b-8m` (8,000,000 NVFP4 KV Tokens on 1× 96 GB)**: Unlocks an **8M-token NVFP4 KV cache** (`7.6×` concurrent 1M contexts, `mem=0.95`, GPU-resident FP8 PLE) for `Qwen4-35B-A3B` via `quasar serve`, `scripts/serve-pro6000.sh`, and `switch-quasar.sh`. Live verified on 1× RTX PRO 6000 96 GB (350 W, 0 errors): **`8,000,000` KV tokens allocated with `11,373 MiB` idle / `9,679 MiB` post-845K-needle free VRAM**, 5/5 `quasar bench` PASS, **128K needle HIT (`19,244 tok/s`) & 845K needle HIT (`42.37 s`, `19,944 tok/s`)**, `T=0.7` C16 `2,194.3 tok/s`.
  - **Automated A/B Regression Gate (`quasar bench --compare <baseline.json>`)**: Supports both live (`--url ... --compare`) and offline (`--compare base.json --candidate cur.json`) diffing with functional/needle regression checks, configurable `--max-regression-pct` (default `5.0%`), `--min-gain-pct` (default `0.0%`, `3.0%` for feature adoption), Markdown diff tables, and deterministic exit codes.
  - **Production `Qwen3.8-524K` Verified Live**: `1,402,496` NVFP4 KV tokens, `2,313 MiB` idle / `1,463 MiB` post-386K free VRAM, 5/5 functional PASS, 128K & 386K needle HIT (`14,754 tok/s`), `A/B Gate Verdict: PASS`, `healthy`, `0` errors. Upstream audit confirmed `sglang@3f85a4d3` + `FlashInfer 0.7.6.post1` remains the latest stable pairing (`0.7.7rc1` pre-release).
- **v0.9.0 (SM120 In-Place NVFP4 QSA Sparse Decode + Wide-Verify `M ≤ 128` + PLE Abort Fix)**:
  - **SM120 In-Place NVFP4 QSA Sparse Decode (`quasar/kernels/qsa_fp4_sparse_decode.py`, `0009` patch)**: Reads packed E2M1 KV + linear E4M3 scales straight from the pool in registers with algebraic `k_g`/`v_g` global-scale folding (0 extra inner-loop FLOPs), SM120 PDL overlap, CUDA-graph-safe shared workspace, and empty-tile/split skipping — completely eliminating `_get_fa2_scratch` KV copies (`cos=0.999993–0.999998`, **1.67×–1.98× faster than `compact_ONLY` alone** at `B=32..128`). Also lifts dense online-FP8 `wide_gemm` cap in `qwen4_exp.py` from `M ≤ 64` to `M ≤ 128`.
  - **Upstream PR `#54948` & `#55079` (`0010` patch)**: Ports `Qwen4ExpPLELayer.drop_prefetch()` abort safety fix (always on) and split-plane GDN prefill fusion (`SGLANG_OPT_GDN_FLASHINFER_PREFILL_FUSION`, opt-in default `0` after honest SM120 A/B showed CUDA `causal_conv1d` beats Triton split-plane conv by +12% on 123K cold prefill).
  - **Verified Live Dual-Model Gains (1× 96 GB, 350 W, 0 errors)**:
    - **`Qwen3.8-524K` (NEXTN, 1.40M KV)**: Idle free VRAM **`2,313 MiB`** (`+242 MiB`), post-load min free **`1,785 MiB`** / post-386K needle **`1,463 MiB`** (`+240–562 MiB` headroom), **110K cold decode `395.7 tok/s` (+29.7%)**, `T=0.7` C16 `1,549.2`, **386K needle HIT (`12,467 tok/s`)**, 5/5 `quasar bench` PASS.
    - **`Qwen4-35B-A3B` (NEXTN + DFlash2, 4M KV, 1M ctx)**: NEXTN **123.5K fresh cold prefill `25,152 tok/s` (`4.91 s`)**, **663K needle HIT (`20,113 tok/s`, 580K dec `468.7` +7.0%)**, `T=0` C1 `434.7–462.7` / C4 `1,229.0`, `38,773 MiB` free VRAM (`+260 MiB`); **DFlash2 (`block_size=8`)** gains **`+910 MiB` free VRAM (`22,883 MiB`)**, `T=0` **C8 `1,677.2` (+13.3%) / C16 `2,215.4` (+19.7%)**, `T=0.7` **C16 `2,036.7` (+13.1%)**, and **C4 warm 90K+4K decode `230.8 tok/s` (+24.8%)**.
- **v0.8.0 (DFlash2 Parallel Block-Diffusion Speculative Decoding + Dynamic QSA Ring)**:
  - **DFlash2 + 96K Rowwise-FP8 FR-Spec (`0007` + `0008` patches)**: Unlocked `--spec-algo dflash` for both `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`, via dynamic QSA pending index-key ring `0008`) and `incoai/Qwen3.8-Flash-Next-DFlash2` (`block_size=4`), scoring DFlash2 candidates directly through Quasar's 96K rowwise-FP8 `lm_head` (**192 MB** vs 970 MB BF16 — **5.05× less HBM**), plus fixed upstream `model_config.py` passing VL YaRN `json_model_override_args` to standalone DFlash drafts and extended `wide_gemm` to `M ≤ 128`.
  - **Verified Live `Qwen4-35B-A3B` + DFlash2 (`block_size=8`, 4M NVFP4 KV, 1M ctx, 350 W, 0 errors)**: `T=0` warm **C1 `451.8–465.3` (+10.5% vs v0.7.0 / +24.0% vs v0.5.0)**, **C2 `807.2` (+15.5%)**, `T=0.7` **C3 `886.4` (+5.7%) / C4 `1,051.1` (+4.9%)**, C4 warm TTFT **`0.570 s` (-6.3%)**, **580K needle HIT (`21,882 tok/s`, dec `440.9`)**, `accept_length=2.88–3.40`, `min_free_vram=21,973 MiB`. `NEXTN` remains selectable for peak C12–C16 (`2,492 tok/s`) & 38.5 GiB free VRAM; `Qwen3.8-524K` keeps `NEXTN` as default after honest A/B (preserves 1.40M KV pool & >1.2 GiB VRAM headroom).
- **v0.7.0 (`Qwen4-35B-A3B` 96K FR-Spec + SM120 Vectorized PDL `nvfp4_kv` + `quasar bench` CLI)**:
  - **`Qwen4-35B-A3B` 96K FR-Spec Builder (`scripts/build-frspec-map.py`)**: Aligns `mixed-96k.pt` with all 33 Qwen4 special/FIM/tool/vision tokens (`248044..248076`, exact `98,304` sorted unique IDs), shrinking draft `lm_head` HBM traffic by **2.53×** (`970 → 384 MB`). Live `Qwen4-35B-A3B-NVFP4` jumps across every concurrency: `T=0` **C1 `421.0` (+12.2%) / C3 `872.6` (+9.4%) / C8 `1,719.2` (+8.3%) / C12 `2,109.3` (+5.8%) / C16 `2,492.2 tok/s` (+3.1%)**, `T=0.7` **C8 `1,588` (+8.3%) / C16 `2,267` (+3.8%)**, **108K cold decode `437.7 tok/s` (+9.8%)**, **562K needle HIT (`20,594 tok/s`)**, **1,014,076-token full 1M needle HIT (`55.1 s`, `18,405 tok/s`)**, and **38,513 MiB free VRAM (+5.31 GiB vs v0.5.0)** with 0 errors.
  - **SM120 Vectorized + PDL `quasar/kernels/nvfp4_kv.py`**: Upgraded `_compact_kv_nvfp4`, `_gather_dequant_kv_vec`, and `_gather_dequant` to contiguous `DIM/2` + `DIM/16` loads unpacked via `tl.interleave` (preserving L2 reuse across NEXTN draft positions) + SM120 `pdl_wait`/`pdl_trigger` overlap; 100.0% bit-exact (`diff=0`), **1.14×–1.24× faster** on SM120 at `B=1..16`; pushes `Qwen3.8-524K` `T=0.7` C16 to **`1,550.3 tok/s` (+2.4%)** with `1,402,496` KV tokens and 386K needle HIT (`1,223 MiB` min free VRAM, 0 errors).
  - **Built-in `quasar bench` CLI (`quasar/runtime/bench.py`)**: Zero-dependency stdlib benchmark & acceptance suite covering 5 functional/VL/Anthropic 2-turn thinking gates, `T=0`/`T=0.7` sweeps, and long-context needle tests (`quick|full|long`, JSON export).
- **v0.6.0 (Storage-Only QSA NVFP4 KV Fix + Dual-Model Speed Polish)**:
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
