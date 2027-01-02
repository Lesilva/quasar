<p align="center">
  <img src="assets/quasar-logo-set/quasar-github-banner-16x9.png" alt="Quasar — Open-source AI inference engine" width="840" />
</p>

<h1 align="center">Quasar</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <strong>Independent Blackwell SM12x LLM Inference Stack (Single- & Multi-GPU)</strong><br/>
  NVFP4 KV Cache (1.48M–8M) · Native FP4 Tensor-Core MoE · NemoChonk-Nano 6.5M KV · DFlash2 & NEXTN · QSA 524K–1M · Host-RAM HiCache
</p>

<p align="center">
  Built directly on upstream <a href="https://github.com/sgl-project/sglang">SGLang</a> + <a href="https://github.com/flashinfer-ai/flashinfer">FlashInfer 0.7.8+</a> + PyTorch 2.15.0 (CUDA 13.2) — zero third-party downstream fork lock-in.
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

**Quasar** (*Qwen Sparse Attention Runtime*) is an Apache-2.0 inference distribution built on upstream SGLang + FlashInfer for running massive hybrid sparse-attention + linear-attention MoE models (**NemoChonk-Nano-95B-A7B / Mistral 5 Nano** `mistral5-nano`, **Agent-Venus-125BA6B & 35BA3B** `agent-venus-125b`, **Qwen3.8 Flash-Next 524K** `qwen38-flash-next`, **Qwen4-35B-A3B Native 1M** `qwen4-35b-a3b`, and future Qwen4 variants) — plus any standard HuggingFace model (**Llama / DeepSeek / Gemma / Qwen3 / BF16 / FP8** via `--profile generic` auto-detection) — across NVIDIA Blackwell SM12x GPUs with automatic hardware detection (`quasar doctor`) and capability-gated fallback on **SM121 (DGX Spark)**, **SM100 (B200)**, and **SM90 (H100)**.

### Proven Production Performance (`Quasar v0.52.0`, 1× RTX PRO 6000 Blackwell 96 GB, 350 W)

<p align="center">
  <img src="assets/bench-card-qwen4-pro6000.svg" alt="Quasar Qwen4-35B-A3B RTX PRO 6000 Benchmark Card" width="49%" />
  <img src="assets/bench-card-qwen38-pro6000.svg" alt="Quasar Qwen3.8-Flash-Next RTX PRO 6000 Benchmark Card" width="49%" />
</p>

#### Same-GPU Multi-Model Head-to-Head (`2027-01-02`, RTX PRO 6000 96 GB · 350 W)

Measured on the exact same RTX PRO 6000 (350 W) across each engine's latest build (`5/5` functional/VL/Anthropic gates PASS & `0` errors; full breakdown in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)). All Quasar CLIs (`serve`, `run`, `switch`, `serve-pro6000.sh`) support `--kv-cache-dtype nvfp4|fp8|bf16` with native SM120 AOT PTX Tensor-Core FP8-KV prefill & decode kernels matching NVFP4 within `2.7%` and automatic anti-OOM KV scaling:

| Metric (`Qwen4-35B-A3B-NVFP4`, True SSE) | Upstream SGLang `main` (`0bcaed99`, `fp8`+`NEXTN`) | Basalt `v0.12.0` `d5f512f9` (`nvfp4` / `int8`, `1M`) | **Quasar `v0.52.0`** (`8.0M` NVFP4 / `4.5M` FP8 + DFlash2) | Quasar vs Upstream SGLang | Quasar vs Basalt `v0.12.0` |
|---|---:|---:|---:|---:|---|
| **GPU KV Pool / Warm Boot / Free VRAM** | `3.75M` / `~255 s` / `2.74 GB` | `13.26M` / `7.92M` elastic (**`2–3 s` API**) | **`8.00M` (`4.5M` `fp8`) / `39–40 s` / `19.1–20.3 GB` free** | **`2.13×` KV · `6.4×` faster boot** | Native HF + GPU PLE · Basalt faster boot |
| **C1 Decode / C2 Agg (`TPOT`)** | — | — *(600 W self-reported)* | **`755.0 dec / 647.9 agg (1.32 ms!)` · `C2 756.7`** 🏆 | **Sub-`1.4 ms` TPOT!** | Native DFlash2 + wide suffix verify |
| **128K Diverse Needle Prefill** (`TTFT`) | `22,847 tok/s` (`5.61 s`) | `33,726` (`3.80 s`) / `30,763` (`4.16 s`) | **`37,988–38,528 tok/s` (`3.32–3.37 s`) / FP8 `37,489`** 🏆 | **`1.66×–1.69×` Prefill (`-2.24 s`!)** | **`+12.6%–+14.2%` vs `nvfp4` · beats Basalt 600 W 64K!** |
| **C4 · T1 / T2 / T3 Agent TTFT** | `1,549 / 126 / 58 ms` | `740 / 261 / 134 ms` (best) | **`610–639 / 121–128 / 116–140 ms`** (`4.89×–5.14×` cache!) | **`2.54×` T1** (`+40%–+116%` Agg) | **`-17% / 2.04× / 1.15×` lower TTFT** |
| **C8 · T1 / T2 / T3 Agent Agg** | `320 / 962 / 1,075 tok/s` | `700 / 1,007 / 1,224 tok/s` (best) | **`748–887 / 1,370–1,587 / 1,245–1,645 tok/s`** 🏆 | **`2.3×–2.8× / +42%–+61%`** | **Sweeps all 3 turns (`+27%–+58%`)!** |
| **C16 `T=0.0` Agg / TTFT / ITL95** | `1,571.5` (`265 ms` / `18.3 ms`) | `1,941–1,947` (`467–470 ms` / `14.9 ms`) | **`2,547.3 tok/s` (`128 ms` / `12.90 ms`)** 🏆 | **`+62.1%` (`-30%` ITL95)** | **`+30.8%` (`3.6×` TTFT · `-13%` ITL95)** |
| **C16 `T=0.7` Agg / TTFT / ITL95** | `1,742.0` (`98 ms` / `18.8 ms`) | `1,907–1,938` (`453–456 ms` / `14.8 ms`) | **`2,335.5–2,455.7 tok/s` (`126 ms` / `13.0 ms`)** 🏆 | **`+34%–+41%` (`-31%` ITL95)** | **`+21%–+27%` (`3.6×` TTFT · lowest ITL95!)** |

| Metric (`NemoChonk-Nano-95B` & `Agent-Venus-125B`, True SSE) | Upstream SGLang `main` (`0bcaed99`/`e605`) | Basalt `v0.12.0` `d5f512f9` (`--kv fp8`, `131K`) | **Quasar `v0.52.0`** | Quasar Advantage |
|---|---:|---:|---:|---|
| **`NemoChonk-Nano-95B` · Warm Boot / `103.3K` / `313.8K` Prefill** | Cannot boot on SM12x | `2 s` API / `18,566` / `— tok/s` | **`46 s` / `22,465.1` (`4.60 s`, `1.86 ms` TPOT) / `20,103.6 tok/s`** 🏆 | **Fused KV+Idx pack + 24T loader · sweeps 350 W Hyperflare (`+2.7%`) & Basalt (`+21.0%`) · first `>20K/s` `314K`!** |
| **`NemoChonk-Nano-95B` · `C1` Decode / `C16 T=0.0` / `C16 T=0.7`** | Cannot boot on SM12x | `474.5` (`det_c1`) / `1,394.0` / `1,293.1` | **`368.3` (`2.72 ms`) / `1,779.7` / `1,591.4 tok/s`** 🏆 | **Double-buffered Marlin Sparse C2 + rename-aware copy spec · `+49.9%` `C16` vs Hyperflare · `+27.7%` vs Basalt!** |
| **`NemoChonk-Nano-95B` · 16K Agent `C4 T3` / `C8 T3`** | Cannot boot on SM12x | `687.1` / `885.0` | **`807.4` (`11.84×`) / `1,051–1,192 tok/s`** 🏆 | **Sweeps all 6/6 turns (`+17.5%` C4 / up to `+34.6%` C8 · up to `1.94×` Hyperflare!)** |
| **`Agent-Venus-125B` (512K) · Warm Boot / `C16 T=0.0` / `128K`** | `—` / `275.5` / `5,839` | — | **`62 s` / `1,197.7` (High-KV `1.72M`: `1,129.7`, `+11.4%`) / `18,037.7 tok/s`** 🏆 | **Pipelined inline `CSF-FW4` TC + Hybrid Dual-BM `ZenMoE` + Tile-Union QSA · `4.35×` `C16` & `3.09×` `128K` vs Upstream!** |

> **Honest summary**: At identical **350 W PL Linux + True SSE** against **Hyperflare `v0.8.0`/`v0.8.1`**, **Basalt `v0.12.0` (`d5f512f9`)**, **Penny Royal `v3.5.4`**, and **unpatched Upstream SGLang `main`**, **`Quasar v0.52.0`** holds the **overall 350 W crowns for cold prefill, concurrency, KV capacity, and multi-turn coding agents across all three flagship models** — hitting **`C1 368.3 dec` (`+37.7%`) / `C16 T=0.0 1,779.7` / `C16 T=0.7 1,591.4` / `103.3K 22,465.1` (`4.60 s`) / `313.8K 20,103.6` / `46 s` warm boot** on `NemoChonk-Nano-95B`, **`C1 755.0 dec` (`1.32 ms` TPOT, `+54%`) / `C16 2,547.3` (`128 ms` TTFT) / `128K 37,988–38,528`** on `Qwen4-35B`, and **`62 s` warm boot / `128K 18,037.7` (`7.095 s`) / `C16 1,197.7`** (plus **`agent-venus-125b-high-kv` `1.72M` KV at `1,129.7` `C16` (`+11.4%`), `<1 s` CSF, `0 B` idle ViT**) on `Agent-Venus-125B` 512K. **Basalt `v0.12.0`** retains advantages in cold API boot (`2–3 s`) and single-stream `C1` on NemoChonk (`300 W 386–406`), while **Hyperflare `v0.8.1`** focuses on 600 W and multi-GPU `DeepSeek-V4.1-Flash`. Full breakdown in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [CHANGELOG.md](CHANGELOG.md).

#### A. `Qwen4-35B-A3B-NVFP4` (`--profile qwen4-35b-1m | qwen4-35b-8m`, Native 1M Context, 96K FR-Spec + NVFP4 Draft Head + FP8 Draft Ring)

| Metric | Result (`v0.35.0`, 1× RTX PRO 6000 · 350 W) | Engine Highlights |
|---|---:|---|
| **Single-stream & Low-Concurrency (`T=0`, C1 / C2)** | **C1 `643–687 tok/s`** (**`1.55 ms` TPOT record!**, **`1,034.0 tok/s`** JSON, **`ITL95 5.45–5.60 ms`**) · **C2 `793.5 tok/s` (`5.85 ms` ITL95)** · **439.3 tok/s** (NEXTN) | Adaptive DFlash2 (`4,6,8`) + Native SM120 3-Stage `cp.async` QSA MQA (`1.87×`) + Zero-Spill TC HC + Overhauled QSA Verify |
| **Multi-Agent Concurrency (`T=0`, C4 / C8 / C16)** | **`1,199–1,206` (`41 ms` TTFT!) / `1,795–1,843` (`3.75 ms` TPOT!) / `2,609–2,649 tok/s` (`5.25 ms` TPOT, `ITL95 12.94 ms`!)** (`8.0M` KV) · **16K Agent `C4 T2 1,134.4` (`100.5 ms`, `6.00×`!) / `C4 T3 1,048.7` / `C8 T1 584.0 ms` / `C8 T2 1,634.1` (`ITL95 9.10 ms`) / `C8 T3 1,625.6 tok/s` (`97.4 ms` TTFT!)** | Zero-Spill SM120 TC HC + Native SM120 QSA MQA + Pipelined `qf_moe_tc` + Templated Split-K PDL GEMV + 5L Aux Fusion |
| **Sampled Concurrency (`T=0.7`, C4 / C8 / C16)** | **`1,108–1,255` (`2.91 ms`!) / `1,664–1,725` (`9.86 ms`) / `2,471–2,523 tok/s`** (**`ITL95 7.2 / 9.5 / 13.05–13.61 ms`**) · `top_p=0.95` **`2,853.9 tok/s`** | `accept_sampling_triton` + Single-call CUDA tie-preserving softmax + Zero-Spill TC HC + Global-Stream Draft PDL |
| **Multimodal VL, Quality & Anthropic / Codex APIs** | **`eval-kl` `96.88%–97.14%` Top-1 (`Mean Sym-KL 0.0159–0.0201`, PASS)** · **5/5 PASS** (`vl_red_blue_png 0.151 s`, Anthropic `0.168 s`) + Codex `/v1/responses` | Simultaneous `tools` + `json_schema`, hardened auth & HTTPS anti-SSRF, native `/v1/messages` & `/v1/responses` |
| **Long-Context Cold Needle (128K – 1.01M)** | **128K `36,424–36,710 tok/s`** (**`3.48–3.52 s`**, **`+13%` faster than Basalt `main`!**) · **386K `32,836.4 tok/s`** (**`11.83 s` first sub-12 s! `2.04 ms` TPOT = `490 tok/s`!**) · **1.01M HIT (`18,405 tok/s`)** | Zero-Spill SM120 QSA FP4 Prefill (`1.29×`) + Native SM120 QSA MQA (`1.87×`) + Zero-MOV `ZenMoE-SM120` + 1-Pass CUDA GDN |
| **L2 Host-RAM & Pure L3 NVMe `fast_file` Restore** | **L2 DRAM `0.431 s` (`338.9K tok/s`)** · **Pure L3 NVMe cold restart `0.898 s` (`162.6K tok/s`, `99.97%` hit)** | Host-RAM NVFP4 HiCache (CUDA 12/13 ABI + shortfall-only reclaim) + stream-ordered Mamba side-state copy + `--host-mlock` |
| **KV Pool & VRAM Margin (96 GB / 84 GB PRO 6000D)** | **8.0M GPU NVFP4 tokens** (**`18.8–19.3 GiB` NVML free** on 96 GB · **`7.3–9.1 GiB` free on 84 GB PRO 6000D**) | Storage-only NVFP4 KV + FP8 E4M3 Draft KV Ring + opt-in `QUASAR_DFLASH_DRAFT_NVFP4` (`-79..-224 MiB`) |

#### B. `Qwen3.8 Flash-Next 524K NVFP4` (`--profile qwen38-512k`, Served as `qwen38-flash-next`, YaRN ×2, Host-Offloaded PLE)

| Metric | Result (`v0.35.0`, 1× RTX PRO 6000 · 350 W) | Engine Highlights |
|---|---:|---|
| **Single-stream & Low-Concurrency Decode** | **C1 `261–300.0` (`3.33–3.83 ms` TPOT)** · **C2 `464–487 tok/s`** · **C4 `691.5–701.6 tok/s` (`51.9 ms` TTFT)** | Zero-Spill SM120 TC HC (`1.32×` `M=1 Aux`) + Native SM120 QSA MQA (`1.87×`) + Overhauled QSA Verify + Templated PDL GEMV |
| **Multi-Agent Concurrency (`T=0` / `T=0.7`)** | **C8 `959.9` (`77.1 ms` TTFT) / `913.3` (`20.57 ms` ITL95)** · **C16 `1,325.0 tok/s` (`10.64 ms` TPOT record!) / `1,276.5 tok/s` (`28.57 ms` ITL95 all-time lowest!)** · **16K Agent `C4 T3 647.7 tok/s` (`9.89×` cache!) / `C8 T2 837.9` (`20.41 ms` ITL95!) / `C8 T3 151–164 ms`** | Zero-Spill TC HC + Native SM120 QSA MQA + Pipelined `qf_moe_tc` + Zero-SMEM `nvfp4_kv` + Fused Draft KV Ring Prep |
| **Long-Context Cold Needle (128K / 184K / 386K / 474K)** | **128K `18,320.0 tok/s` (`6.988 s` first sub-7 s!, `2.47 ms` TPOT)** · **184K `17,607–17,789 tok/s` (`10.38–10.48 s`)** · **386K `17,041.8 tok/s` (`22.816 s` first `>17K`!, `2.14–2.58 ms` TPOT)** · **474K HIT (`13,647 tok/s`)** | Zero-Spill SM120 QSA FP4 Prefill (`1.29×`) + Zero-MOV `ZenMoE-SM120` (`-1.77 ms/48L`) + Native SM120 QSA MQA (`1.87×`) |
| **Quality, VL & Anthropic Gates** | **`eval-kl` `94.79%–97.14%` Top-1 (`PASS`)** · **5/5 PASS** (`vl_red_blue_png 0.165 s` + Anthropic thinking) | Verified KL-gated across every release with `0` runtime errors |
| **KV Pool & Stability (524K YaRN, 1× 96 GB)** | **1,700,000 NVFP4 tokens** (**`2,385 MiB` startup / `2,213 MiB` post-`386K` free VRAM — `+40 MiB` more headroom!** `C16`, `mamba=64`, 4-bucket graph, `0` errors) | Multi-bucket `record_stream` VRAM recovery + FP8 E4M3 Draft Ring (`0.36 GB`) + Zero-`normed` HC v2/v3b |

#### C. `Agent-Venus-125BA6B-NVFP4` (`--profile agent-venus-125b | agent-venus-125b-512k`, Native 256K / Verified 512K YaRN, SM120 AOT Block-FP8 MTP or Cross-Spec `DFlash2`)

| Metric | Result (`v0.47.0`, 1× RTX PRO 6000 · 350 W) | Engine Highlights |
|---|---:|---|
| **Single-Stream & Concurrency (`T=0` / `T=0.7`)** | **GB202 Persistent MoE+Shared (`M=1..16`) + Block-FP8 MTP**: **det_c1 `384.3`★ (`prose 287.0` / `coding 423.6` / `json 447.6`)**, **C4 `T=0.0 606.0`★**, **C8 `T=0.7 806.7`★**, **C16 `1,202.0` (`T=0`) / `1,194.4 tok/s` (`T=0.7`, `4.77×` upstream!)** | Single-launch GB202 persistent NVFP4 MoE + fused Rowwise-FP8 Shared Expert (`1.29×` `M=16`) + SM120 AOT PDL Block-FP8 MTP MoE + QSA `COMPACT12` + 1-launch NVFP4 KV store |
| **16K Multi-Turn Coding Agent (`C4 / C8`)** | **C4 T3 `607.1 tok/s`** (**`7.30×` cache**, **`4.59 ms` TPOT**) · **C8 T1 `457.8`★ / T3 `891.2–934.0 tok/s`** (**`3.54×` upstream**) | 4-bucket `[512..4096]` prefill CUDA graph + QSA `union_attn_fp8` prefill + 1-pass CUDA GDN prefill + `qwen3_coder` / `qwen3` parsers |
| **Long-Context Needles (`128K` / `131K` / `386K` / `474K` YaRN)** | **128K `17,638.2 tok/s`★ (`7.25 s`)** · **131K `18,506.8 tok/s` (`7.09 s` — `3.17×` upstream!)** · **386K `16,316 tok/s`** · **474K (`477K`) `15,848 tok/s` (HIT)** | QSA `union_attn_fp8` (`+45%`) + `ZenMoE-SM120` prefill + HC quad prefill + 1-pass CUDA GDN prefill (`1.59×`) |
| **Quality, VL, Tools & VRAM Headroom** | **`eval-kl 98.44%` Top-1 (`Mean Sym-KL 0.0139`, 512K YaRN PASS)** · **5/5 PASS** · **`1.48M` KV (`2,107 MiB` free default · `4,563 MiB` free w/ opt-in 0-ULP `CSF`, `+2,725 MiB` compressed!)** | Right-sized `ZenMoE` prealloc + 0-ULP `CSF` MoE scale compression (`QUASAR_CSF_MOE_SCALES=1`) + `0` errors |

#### D. `NemoChonk-Nano-95B-A7B-Preview` (`--profile auto | mistral5-nano`, Native 1M Context, SM120 `mxf8f6f4` MXFP8 TC + W4A8 MXFP4 Prefill/Decode MoE + WY-GDP + NVFP4 `288B` Sparse-MQA)

| Metric | Result (`v0.47.0`, 1× RTX PRO 6000 · 350 W) | Engine Highlights |
|---|---:|---|
| **GPU NVFP4 KV Pool (`mamba=80`, `C16`)** | **`6.50M` (`mem=0.935`) / `7.47M` (opt-in inline Marlin CSF `+2,058 MiB`!)** · **`3,689 MiB` free VRAM** | AOT PTX `e2m1x2` NVFP4 KV writer (`1.14×–1.50×`, 0-byte diff) + reuse-aware L2 Sparse-MQA (`1.11×` @ `103K`) + zero-extra-VRAM Marlin weight sharing |
| **Streaming Decode (`T=0.0` / `T=0.7`, C1 – C16)** | **C1 `357.7` agg / `387.5` decode★ (`2.58 ms` TPOT!)** · **C4 `800.0`** · **C8 `1,182.9–1,201.6`★** · **C16 `1,726.8 tok/s`★ (`T=0.0`, `+23.9%` vs Basalt, `+45.5%` vs Hyperflare!) / `1,556.6–1,580.3 tok/s` (`T=0.7`)** | Native SM120 `mxf8f6f4` pre-quantized MXFP8 TC GEMM + fused MXFP8+ReLU² & MoE+`fc2_norm` + `262K` rowwise-FP8 `lm_head` + SMEM-fused GDP (`B=1..16`) |
| **16K Agent & Long-Context Prefill (`67K`–`103K`–`313K`)** | **`16K` Agent `C4 T3 781.9–799.5`** · **`C8 T3 1,233.9 tok/s`★ (`2.0×` Hyperflare, `+39.4%` Basalt!)** · **`103K 20,419.8 tok/s` (`20,508` @ `8K`) / `67K 20,790.5 tok/s` / `313K 17,785 tok/s`** | Fused `clamped_relu2 → 128×4` MXFP8 (`1.39×–2.01×`) + reuse-aware Sparse-MQA L2 (`1.11×`) + W4A8 MXFP4 Prefill MoE (`BM=64` @ `>=6K`) + AOT WY-GDP Prefill |
| **Quality, VL, Tools & Anthropic Gates** | **`eval-kl 98.18%` Top-1 (`377/384`, `Mean Sym-KL 0.005479`, `6/6 PASS`)** · **5/5 PASS** (`vl`, deterministic `anthropic 200`) | Auto-detected `mistral` tool/reasoning parsers + Pixtral VL |

## Architecture & Repository Layout

See [CHANGELOG.md](CHANGELOG.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/HARDWARE.md](docs/HARDWARE.md), [docs/COLAB.md](docs/COLAB.md), [docs/CLOUD_DEPLOY.md](docs/CLOUD_DEPLOY.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/ROADMAP.md](docs/ROADMAP.md), and [docs/RELEASING.md](docs/RELEASING.md).

```text
quasar/
├── quasar/csrc/          # 36 AOT SM12x CUDA/C++ sources (Fused KV+Idx Sparse-MQA, Tile-Union QSA, Pipelined Inline CSF-FW4 TC MoE, Hybrid Dual-BM ZenMoE, Marlin Union-K Sparse C2, Parallel Safetensors/PLE/O_DIRECT Engram Loaders, 2.25 bpw Trellis SM120, Screened lm_head, 80 MiB L2 Indexer, WY-GDP)
├── quasar/kernels/       # Triton/Python wrappers for SM120 AOT kernels, online rowwise-FP8, wide_gemm, prefill_fp8_fusion, suffix proposer, compact-sparse C2
├── quasar/runtime/       # SGLang hooks, hardware.py, fast_safetensors.py, vit_offload.py, deepseek41_offload.py, pcie_expert_streamer.py, suffix_proposer.py, frspec_ring.py, memlock.py, bench.py, eval_kl.py, `quasar` CLI
├── patches/sglang/       # 71 sequential CI-verified patches on upstream sgl-project/sglang@bc47ea1a (+ 4 FlashInfer SM120 patches)
├── docker/Dockerfile     # Standalone CUDA 13.2.1 + PyTorch 2.15.0 + FlashInfer 0.7.8 + SGLang + Quasar (sm_120a+sm_121a fatbin)
├── docker-compose.yml    # 1-command Quasar (ghcr.io/lesilva/quasar:latest) + Open WebUI production stack
├── .github/workflows/    # ci.yml (static + sequential patch verification) & release.yml (GHCR + prebuilt SM12x .so + CHANGELOG release notes)
├── notebooks/            # Quasar_Colab_G4.ipynb — 1-click Google Colab G4 (RTX PRO 6000 96 GB) deployment
├── scripts/              # install-native.sh, build-image.sh, serve.sh, serve-pro6000.sh, build-frspec-map.py, verify-quasar.py
├── docs/                 # ARCHITECTURE.md, HARDWARE.md, COLAB.md, CLOUD_DEPLOY.md, BENCHMARKS.md, ROADMAP.md, RELEASING.md, PORTING_MATRIX.md
├── CHANGELOG.md          # User-facing release notes for every tagged version
└── tests/                # Static, Colab notebook AST, cross-arch SM121/SM100/SM90, generic/BF16/FP8/Mistral5 profiles, SSE bench & sequential patch CI tests
```

## Quick Start

### Option A: 1-Click Cloud Deploy on Google Colab G4 (`RTX PRO 6000 96 GB`) — No Local GPU or Docker Needed

Have **Google AI Pro** or **Google AI Ultra** Colab compute units? Click the badge above (or see [docs/COLAB.md](docs/COLAB.md)) to launch **Quasar** on a **96 GB RTX PRO 6000 (~177 GB RAM)** in ~3 minutes with a secured OpenAI/Anthropic API endpoint!

### Option B: Zero-Docker Native Install + 1-Command `quasar run` (Colab / RunPod / Vast.ai / Bare-Metal Ubuntu)

```bash
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
quasar doctor
quasar run nemochonk-nano       # NemoChonk-Nano-95B-A7B (6.50M NVFP4 Sparse-MQA KV, 1,648 tok/s C16, 2.0 GiB free!)
quasar run agent-venus-125b     # Agent-Venus-125BA6B-NVFP4 (256K native / 512K YaRN, 1.48M KV, 71% FP8 MTP!)
quasar run qwen4-35b-8m-dflash  # 8.0M NVFP4 KV + 0.08 GB DFlash2 Ring (1,028 tok/s C1 on PRO 6000!)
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

# Or hot-switch your active Docker container between NemoChonk-Nano, Agent-Venus, Qwen3.8, and Qwen4-35B in 1 command:
quasar switch mistral5-nano    --model-dir /models/nemochonk-nano-95b-a7b-preview
quasar switch agent-venus-125b --model-dir /models/agent-venus-125ba6b-nvfp4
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

See [CHANGELOG.md](CHANGELOG.md) and [GitHub Releases](https://github.com/Lesilva/quasar/releases) for full release notes and prebuilt SM12x binaries.

- **`v0.47.0` (Latest)**: Single-launch GB202 persistent NVFP4 MoE + fused Rowwise-FP8/BF16 Shared Expert megakernel (`M=1..16`, `1.38×–1.47×` on `Qwen4-35B` `M=1` and `1.29×` on `Agent-Venus-125B` `M=16`) pushing **`Agent-Venus-125B` 512K** to all-time records (**`det_c1 384.3`**, **`C4 T=0.0 606.0`**, **`128K 17,638`**, **`2,107 MiB` free VRAM** — or **`4,563 MiB`** with opt-in 0-ULP `CSF` scale compression saving `+2,725 MiB` across 48L!) and **`Qwen4-35B-A3B`** to **`C1 534.8–606.7` / `coding 746.7` (`1.34 ms` TPOT)**; AOT SM120 PTX `e2m1x2` NVFP4 KV packing (`1.14×–1.50×`, bit-exact), fused prefill `clamped_relu2 → 128×4` swizzled MXFP8 (`1.39×–2.01×`), and reuse-aware Sparse-MQA L2 residency (`1.11×` @ `103K`) pushing **`NemoChonk-Nano-95B`** to **`C1 decode 387.5 tok/s` (`2.58 ms` TPOT)**, **`C16 1,726.8 tok/s`**, **`16K` Agent `C8 T3 1,233.9 tok/s`**, and **`103K` prefill `20,420–20,508 tok/s`** (`3,689 MiB` free VRAM; opt-in inline Marlin CSF saves `+2,058 MiB` for `7.47M` KV); plus 0-ULP `BF12+CSR` `lm_head`, single-launch DSMEM router, and deterministic `temperature=0` Anthropic thinking gate.
- **`v0.46.0`**: Native SM120 hardware `mxf8f6f4` pre-quantized MXFP8 Tensor-Core GEMM (eliminating 192-CTA tail wave on 188-SM GPUs, up to `1.73×` vs FlashInfer), fused MXFP8+ReLU² / MoE+`fc2_norm` / single-CTA route / `262K` rowwise-FP8 `lm_head` pushing **`NemoChonk-Nano-95B`** to all-time **`16K` Agent records (`C4 T3 799.5` / `C8 T3 1,225.6 tok/s`, `+38.5%` & `2.50×` TTFT vs Basalt `v0.12.0`!)**, first sub-20 ms `C16` ITL50 (`19.94 ms`, `1,685.7 tok/s`), and **`3,631 MiB` free VRAM (`+722 MiB`)**; SM120 AOT PDL Block-FP8 MTP MoE, pipelined `MAXT=4` DP4A NVFP4 MoE, and tuned Venus `o_proj`/`in_proj_ba`/`index_q_proj`/`mtp_fc` `wide_gemm` lifting **`Agent-Venus-125B` 512K** to **`C16 T=0.7 1,194.4 tok/s` (`4.77×` upstream)**, **`16K` Agent `C8 T3 934.0`**, **`det_c1` JSON `446.1` (`2.24 ms`)**, and **`1,985 MiB` free VRAM (`+486 MiB`)**; plus DFlash2 optimizations & upstream `#57362` PDL backport lifting **`Qwen4-35B-A3B`** to **`1,104.6 tok/s` JSON (`0.91 ms` TPOT)** and **`1,645.4 tok/s` `C8 T3` Agent (`+34.5%` vs Basalt `v0.12.0`)**.
- **`v0.45.0`**: Native SM120 block-scaled W4A8 MXFP4 Prefill MoE (`1,083 TFLOP/s`, zero extra weight VRAM), AOT CUDA 2-stage WY-GDP Prefill (`3.17×`), `M=1..128` PDL MXFP4 MoE + Rowwise-FP8 GDP/lm_head + AOT Shortcut + `--hybrid-cache-checkpoints-level 3` pushing **`NemoChonk-Nano-95B`** past **`20,385–20,803 tok/s` prefill (`+9.5%–+10.3%` vs Basalt)**, **`C16 1,698.9` (`+20.9%` vs Basalt)**, and **6/6 `16K` Agent sweep (`C4 T1 920 ms` / `C8 T3 1,204.5 tok/s`)** at `eval-kl 98.18%`; QSA `COMPACT12` (`4 CTAs/SM`), `union_attn_fp8` prefill, Dual-N NVFP4 MoE TC, and zero-spill two-stage PDL NormGated GEMV lifting **`Agent-Venus-125B` 512K** to **`C16 1,214.9 tok/s` (`4.41×` upstream)** & **`131K 18,483 tok/s` (`3.17×`)**; plus auto-adaptive DFlash2 `4,6,8` defaults and `hc_mix_prefill` prewarm pushing **`Qwen4-35B-A3B`** to new all-time records (**`128K 38,359 tok/s` / `3.34 s`**, **`C16 2,704.4 tok/s`**).
- **`v0.44.0 – v0.44.1`**: Extended SM120 AOT PDL MXFP4 Clamped-ReLU² MoE across `M=1..64` (10/10 Cold-L2 wins `1.04×–1.20×`, up to `+1.30 ms/31L`, `5/5` bit-exact CUDA Graph, zero extra VRAM) pushing `NemoChonk-Nano-95B` past **`310.9 tok/s` `C1` decode (`3.22 ms` TPOT)**, **`C8 934.8` / `C16 1,242.7` unique** & **`C16 1,476.3` std**; promoted high-VRAM `Qwen4-35B` to `chunk=4096` + `[4096]` single-bucket prefill graph + `QUASAR_MC_TOPK=1` + `2×` prefill pad guard + SM120 startup prewarm (`0027–0029`) setting **`128K` prefill `36,930 tok/s` (`3.46 s`)** and lifting `Agent-Venus-125B` 512K to **`C16 T=0.7 1,064.3`**.
- **`v0.43.0`**: Zero-spill SM120/SM121 AOT PDL MXFP4 Clamped-ReLU² MoE (`1.04×–1.14×` `M=1..16`, zero extra VRAM), Fused GDP Decode/Verify (`1.30×` `B=1`, `cos=1.000000`), and short-prefill prewarm pushing `NemoChonk-Nano-95B` to **`295.8 tok/s` `C1` decode (`3.38 ms` TPOT, `+7.7%`)**, **`5.5×–7.3×` faster cold `C1/C2/C4` TTFT**, and **`eval-kl 99.48%` (`Sym-KL 0.00139`)**; 1-launch zero-SMEM NVFP4 KV store (`3.08×`), 1-pass CUDA GDN prefill on `FlashInferGDNKernel`, and SM120 `ReplaySSM` pushing `Agent-Venus-125B` 512K to **`C16 1,125.3 tok/s`**, **`128K 17,267 tok/s`**, and **`+142 MiB` free VRAM**; plus DFlash2 `G_PAD` conv-norm fusion, single-launch PDL lazy selector, and CUDA top-p / `fused_draft_sample` V2 pushing `Qwen4-35B` to **`16K` Agent `C8 T3 1,637.2 tok/s`** (all-time record), **`128K 33,039 tok/s`**, and **`12.78 ms` `C16` ITL95**.
- **`v0.42.0`**: SM120/SM121 AOT PDL MXFP8 W8A16 GEMV (`1.18×` `M=1` / `1.11×` `M=2`, `16×` tighter precision, `eval-kl 98.96%`), upgraded `BQ=64` / `G=1` Sparse-MQA Indexer (`-24%` `327K` prefill, `2.7 µs` decode), full DFlash2 SM120 runtime port + mixed-chunk scheduler restoration (`Qwen4-35B` unique `C8 +72.6%` / `C16 +64.3%`), and Triton 3.9 MTP configs (`Agent-Venus-125B` `C16 1,099.3 tok/s`).
- **`v0.41.0`**: Native SM120 zero-padding `H=4` FP8 Tensor-Core Sparse-MQA Indexer (`3.33×–4.80×` vs DeepGEMM 32H, `0.000e+00` bit-exact, `0` spills), pushing `NemoChonk-Nano-95B` `327K` pure GPU prefill **`+25.2%` to `12,243 tok/s` (`26.77 s`, `-6.75 s`)**, cutting `C1` cold TTFT **`6.9×` (`803 → 116 ms`)** & cold boot `-46 s` with `+476 MiB` extra free VRAM (`2,811 → 2,111 MiB` post-327K); plus full SM120 fusion re-unlock (`0018` in-place NVFP4 QSA prefill + `fused_gate=True`, `0019` HC/PLE boundary fusion + GDN/MoE PDL + prefill FP8) lifting `Qwen4-35B` `C4` **`+58.5%` (`910.3 tok/s`)** & sub-4 s `128K` (`32,250 tok/s`) and `Agent-Venus-125B` 512K `C4` TTFT **`2.1×`** & `128K` `16,457 tok/s`.
- **`v0.40.0`**: Major platform rebase onto upstream `sglang@bc47ea1a` + `PyTorch 2.15.0` + `CUDA 13.2` + `FlashInfer 0.7.8` (slimming `123 → 17` sequential patches); Day-0 **`NemoChonk-Nano-95B-A7B-Preview`** with zero-spill SM120 AOT PTX Tensor-Core NVFP4 `288B` Sparse-MQA (**`6.50M` GPU KV pool**, `eval-kl 98.18%` / `Sym-KL 0.0034`, `1.09×–1.71×` vs Triton FP8), exact SM120 Chunked WY-GDP fixing upstream's 1-ULP `safe_exp` bug (`cos 0.999989`, `113×` lower error, `1.06×–2.40×` faster), `128×` lower cold `T=0.7` TTFT (`7,445 → 58.1 ms`), and full 3-model gate parity across `NemoChonk-Nano`, `Agent-Venus-125B` (`512K YaRN`, `1.48M` KV), and `Qwen4-35B-A3B` (`8.0M` KV + CUDA-graph-folded DFlash2 FP8 `lm_head`).
- **`v0.34.0 – v0.36.1`**: First-class `Agent-Venus-125BA6B` (`256K` native & lossless `512K` YaRN `eval-kl 98.44%`, Cold-L2 tuned block-FP8 MTP MoE, `474K 15.8K tok/s`), native SM120 FP8 TC QSA prefill & 3-stage `cp.async` decode MQA indexers (`1.71×–1.87×`), zero-spill QSA NVFP4 prefill & `M=1..128` TC HyperConnection, zero-MOV `ZenMoE-SM120`, and sub-7 s `128K` / sub-12 s `386K` records.
- **`v0.33.0`**: Full PLE+HC boundary fusion (`1.35×–1.36×` Prefill, `1.05×–1.30×` Verify/Decode), zero-overhead generalized `ZenMoE-SM120` for dynamic `(E, TopK)` / `TP=2` / Day-0 `H=3072` (1-cycle magic-multiplier scatter, 0 spills), AOT CUDA PDL `RMSNormGated+FP8 GEMV` (`1.14×–1.29×`), `ReplaySSM HV>=48` `192-CTA` C1 (`1.14×–1.17×`), direct-write DFlash2 selector + Draft PDL, Strided-Q zero-copy QSA prefill (`1.035×–1.103×`), opt-in `QUASAR_DFLASH_DRAFT_NVFP4`, and 18 upstream SGLang security/logprob/graph/DSML backports (`Qwen4-35B` `C16 T=0.0` **`2,649.2 tok/s` / `12.94 ms` ITL95**, `C16 T=0.7` **`2,485.3`**, `C8 T2` **`1,634.1 tok/s`**; `Qwen3.8` `C16 T=0.0` **`1,312.5 tok/s`**, `C2 477.6`, `C8 956.3`, `128K 18,226` / `184K 17,576` / `386K 16,708 tok/s` / `2.24 ms` TPOT, `eval-kl 96.88%`).
- **`v0.32.0`**: 1-pass SM120 AOT CUDA GDN `Conv1d+SiLU+QKV+L2Norm` (`1.59×` on `Qwen3.8`, `1.38×` on `Qwen4-35B`, `1.67×` Day-0 on `H=3072`), token-tiled PLE varlen conv + fused outer residual-add (`1.27×` / `-7.68 GB/4K`), multi-bucket VRAM recovery (`+1,044/+1,142 MiB` on `Qwen3.8`), deferred `ZenMoE-SM120` shared-expert overlap (`-1.22 ms/40L` on `Qwen4-35B`), FP16-MMA `hc_mix_wide` (`1.06×–1.32×`), 31 Cold-L2 PLE/indexer `wide_gemm` winners, high-batch QSA verify Split-K (`1.16×–1.41×`), and simultaneous `tools` + `response_format`.
- **`v0.31.0`**: Multi-bucket prefill CUDA graphs (`512..4096`) + 2× padding guard + zero-spike startup prewarm, fused shared-gate `ZenMoE-SM120` prologue, 1-pass GDN QKV split+L2Norm, Prefill FP8 fusion suite, 105 Cold-L2 `wide_gemm` Split-K winners, and adaptive CUDA `gdn_verify_conv` (`Qwen3.8` `128K` `18,000 tok/s`, `C16 1,296.0`, `C4/C8` `9.9×/9.1×` agent cache; `Qwen4-35B` `128K` `31,831 tok/s` / `1.55 ms` TPOT).
- **`v0.30.0`**: 4-kernel PDL + Swapped-Grid `ZenMoE-SM120`, full-48L long-`K` PDL GEMV (`K<=12800`), FP16-MMA `wide_gemm`, Prefill HC v3b, unified QSA MTP KV-only fast path (`DMTP`+`NEXTN`), SM120 `tiny_gemm` MMA (`M<=64`), Triton DFlash2 Top-K/Top-P (`3×–12.3×`), and tool-call EBNF LRU cache.
- **`v0.29.0`**: Full-layer SM120 Programmatic Dependent Launch (PDL) with native FP16-MMA HC boundary (`1.42×–1.72×`), dual BF16/FP8 PDL GEMV (`1,514–1,563 GB/s`), and `5.1×–5.8×` PDL MoE router; Chunk-0 SM120 FP4-pool QSA prefill (`3.39×` on `Qwen3.8`, `5.18×` on `Qwen4-35B`); deterministic `TopK-v2` (`2.80×` @ 128K) & zero-div TileLang MQA; generalized QSA grouped verify MQA (`d∈{2,3,4,8}`); active-pages CUDA-graph metadata (`3.66×–5.00×`); `75 s` keep-alive & HiCache shutdown fix.
- **`v0.28.0`**: Zero-`normed` per-branch-FP8 prefill HyperConnection (`-82 MiB` VRAM, `1.22×–1.58×`), hybrid union `FP8-PV` + fused sigmoid output gate SM120 QSA prefill (`1.28×–1.37×`), native FP8 E4M3 DFlash2 `2K`-ring draft KV (`1.29×–1.37×` + 50% smaller draft KV, `+660 MiB` free VRAM on `Qwen3.8`), 1-launch strided NVFP4 KV quant+scatter (`4.1×–4.9×`), non-pow2 `G_PAD` DFlash2 conv fusion, GDN padded-chunk skip + SM120 extend-attention tuning, stream-ordered HiCache Mamba copies & COW fix, and unified Qwen4 OpenAI thinking/tool-error APIs (`Qwen4-35B` `128K` `30,597 tok/s`; `Qwen3.8` `128K` `16,503` / `184K` `16,260 tok/s` / `2,359 MiB` free).
- **`v0.27.0`**: DFlash2 NVFP4 Marlin draft `lm_head` (`1.50×–1.79×` vs FP8, `Qwen4-35B` `C1` `687.4` / `struct_json 1,034.0`, `128K 29,867`, 16K Agent `C4 T3 1,045.2` & `C8 T3 1,551.2 tok/s`), generalized SM120 FP4-pool QSA sparse prefill (`GRP=12` + Tensor-Core wide kernel, `Qwen3.8` `128K 15,878` & `C16 1,241.0` / `ITL95 28.93 ms`), single-launch Triton draft param resolver (`2.17×–2.83×`), zero-temp-alloc PLE prefill (`+98 MiB` VRAM), API hardening, and RTX PRO 6000D 84 GB fixes (#3: `int64` QSA verify guard, `auto` profile fix, full `8M` KV unlock).
- **`v0.26.0`**: Single-call CUDA top-p speculative verification (`1.47×–3.32×`, bit-exact), prefill HyperConnection 3→1 boundary fusion (`1.36×–1.40×`), Codex CLI `/v1/responses` namespace flattening & prefix preservation, dedicated Qwen-VL video preprocessing thread, and 6/6 multi-agent sweep (`Qwen4-35B` `C16 T=0.0 2,618.7` / `T=0.7 2,523.2 tok/s`; `Qwen3.8` `128K 15,787.9` / `184K 15,619.5` / `C8 T3 728.4 tok/s`).
- **`v0.25.0`**: Full-chain Qwen4/Qwen3.8 PLE Triton fusion (`6.1×–8.3×` norm-gate-norm + `1.35×–2.67×` short-conv), SM120/SM121 4-row grouped verify MQA (`2.33×–5.15×` @ 128K), early draft weight sharing (`+1.60 GB` VRAM), private SM120 NVFP4 Marlin MTP draft `lm_head`, non-blocking HiCache Mamba slot parking, and Qwen4 tool-media alignment.
- **`v0.24.0`**: Mixed-chunk prefill+decode unlock on QSA (`-17%` to `-39%` mixed-load ITL), direct-write DFlash2 context KV, cumulative-survival verify pruning, Mamba branch-tail checkpoints (`99.0%` post-fork reuse), async batched HiCache write-through, graceful `--host-mlock`, and single-pass SM120 FP8TC.
- **`v0.20.0 – v0.23.0`**: AOT SM120 PTX NVFP4 Tensor-Core QSA verify attention, zero-dead-zone HyperConnection `M=1..255`, GDN ReplaySSM lazy-fold & staggered flushes, full-layer DFlash2 FP8 backbone, fused shared-expert gate-add, session-affinity Radix/Mamba pinning, and Day-0 SM12x model matrix.
- **`v0.15.0 – v0.19.x`**: AOT `ZenMoE-SM120`, generalized multi-GPU `TP > 1` FP4 TC MoE, `0.18 GB` DFlash2 Draft KV Ring, L2 Host-RAM & L3 NVMe `fast_file` HiCache, 1-click Google Colab G4 notebook, zero-Docker native installer, and prebuilt dual-arch GHCR images.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
