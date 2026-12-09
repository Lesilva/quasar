# Quasar Roadmap (`v0.8.0` → `v1.0.0`)

Quasar is an independent Apache-2.0 Blackwell SM12x LLM inference stack (`RTX PRO 6000 / 6000D / PRO 5000 / RTX 5090 / GB10` + multi-GPU `--tp N`) built directly on upstream `sgl-project/sglang` + `FlashInfer`. Every milestone is gated on bit-exact/KL verification, `min_free_vram >= 1,024 MiB`, zero runtime errors, and honest A/B pruning (`quasar bench --compare`).

Starting with `v0.16.0`, Quasar advances along two parallel tracks:
- **Track A (Engine & Models)**: SM12x kernel speedups, next-gen speculative decoding (DMTP, Adaptive DFlash2), faster startup, and Day-0 flagship Qwen4 support.
- **Track B (Zero-Friction UX & Open-Source Adoption)**: Ollama-style 1-command UX, 30-second Claude Code / Cursor / Open WebUI onboarding, shareable benchmark scorecards, 1-click cloud GPU templates (Colab / RunPod / Vast.ai), and prebuilt GHCR images.

---

## Released Milestones (`v0.8.0` – `v0.15.0`)

### `v0.8.0` — DFlash2 Block-Diffusion Speculative Decoding *(Released)*
- Parallel block drafting (`DFLASH`) for `Qwen4-35B-A3B-Dflash2` (`block_size=8`) and `Qwen3.8-Flash-Next-DFlash2` (`block_size=4`), wired into Quasar's 96K rowwise-FP8 `lm_head` (`0007` + `0008`).

### `v0.9.0` — SM120 Deep Kernel Wave *(Released)*
- SM120 in-place NVFP4 QSA sparse decode (`qsa_fp4_sparse_decode.py`, `0009`), `+240–910 MiB` VRAM saved, `+29.7%` Qwen3.8 110K decode, `+19.7%` Qwen4 DFlash2 C16, plus `#54948` + `#55079` (`0010`) and wide-verify `M ≤ 128`.

### `v0.10.0` — 8M NVFP4 KV Profile & Automated A/B Bench *(Released)*
- `--profile qwen4-35b-8m` (8,000,000 NVFP4 KV tokens on 1× 96 GB, `9,679 MiB` free post-845K needle HIT) and `quasar bench --compare` automated A/B regression gate.

### `v0.11.0` — GDN Linear-Attention Verify Wave & DFlash2 Aux Graphs *(Released)*
- SM120 GDN verify `BV=8` + CUDA verify conv + tiled ReplaySSM (`0011`, `#55370` + `#55489`), DFlash2 pre-captured aux graphs + grammar stream flush (`0012`, `#55462` + `#55540`).

### `v0.12.0` — SM120 Rowwise-FP8 HC Boundary Fusion & Sparse Prefill CUDA *(Released)*
- Rowwise-FP8 HC layer-boundary fusion (`0013`) pushing Qwen4 DFlash2 C1 to **`532.8 tok/s`** and NEXTN C16 to **`2,646.2 tok/s`**; SM120 CUDA sparse GQA prefill + `tiny_gemm` router (`0014`, `#55377` + `#55496`); hardened dual-color `vl_red_blue_png` gate.

### `v0.13.0` — Qwen3.8 1.71M GPU NVFP4 KV Pool & Host-RAM NVFP4 HiCache *(Released)*
- Expanded `Qwen3.8-524K` GPU NVFP4 KV pool to **`1,714,240` tokens** (`+22.2%`, 3.27× 524K, 3/3 128K/386K/480K needles HIT) via `0015` (`#48252` + `#48258` + full NVFP4 draft KV), `0016` (`#55533` QSA/MTP draft-extend opts), and `0017` (`#55481` `MHATokenToKVPoolFP4Host` `+4.30M` L2 Host-RAM NVFP4 KV).

### `v0.14.0` — Multi-GPU Auto-Sizing (`PRO 6000D` / `PRO 5000` / `5090` / `--tp N`) & `qwen38-flash-next` *(Released)*
- Hardware auto-discovery & `quasar doctor` (`hardware.py`, `docs/HARDWARE.md`), `QUASAR_CUDA_ARCHS` multi-arch build, SM12x/TP guards, unified `scripts/serve.sh`, and `qwen38-flash-next` model ID standardization.

### `v0.15.0` — 1-Click Google Colab G4 (`RTX PRO 6000`), Zero-Docker Installer & Prebuilt SM120 Binary *(Released)*
- 1-click `notebooks/Quasar_Colab_G4.ipynb` (`docs/COLAB.md`), `scripts/install-native.sh` with 0.5 s SHA256-verified prebuilt SM120 `qfuse_ext.so` download, native runtime auto-env parity, and `--api-key` auth.

---

## Upcoming & Active Releases (`v0.16.0` → `v1.0.0`)

### `v0.16.0` — Viral UX, 1-Command Agent Ecosystem & Fast Cold-Disk Startup *(Released)*
- **Track A — Fast Startup (`0018`, Upstream PR `#55317`)**:
  - Background 8-thread local safetensors page-cache warmup (`checkpoint_warmup.py`), selective MTP draft shard filtering (`checkpoint_weight_filter`), O(1) Qwen4 expert-name matching, and 4 MiB chunked Marlin FP4 scale permutation — cutting cold-disk launch time by **2–3×** on Colab G4 and local workstations.
- **Track B — 1-Command Onboarding & Shareable Telemetry**:
  - **`quasar run <preset>`**: Ollama-style single-command launcher (`qwen4-35b`, `qwen4-35b-dflash`, `qwen4-35b-8m`, `qwen38`, or any HF `org/repo`) combining hardware auto-sizing, model/draft download, and serving.
  - **`quasar connect <client>`**: Ready-to-run config generator & launcher for `claude-code` (with `--exec`), `cursor`, `cline`, `open-webui`, `openai`, and `anthropic` — connects Google Colab G4 tunnels to Claude Code in 30 seconds.
  - **`quasar bench --card bench.svg` & `quasar card`**: Zero-dependency dark-mode SVG & Markdown hardware benchmark scorecards built for sharing on X, `r/LocalLLaMA`, and GitHub.
  - **`quasar top`**: Zero-dependency live ANSI terminal dashboard (tok/s sparkline, spec accept length, NVFP4 KV utilization bar, GPU power/temp/VRAM).
  - **`docker-compose.yml`** (1-command Quasar + Open WebUI) and bilingual **`README.zh-CN.md`** for the Chinese PRO 6000D / 5090D / Colab AI Ultra community.

### `v0.17.0` — Speculative Decoding 2.0 (Adaptive DFlash2 + DMTP), Qwen4-35B Vision Fix & Cloud Templates *(Released)*
- **Track A — Speculative Decoding 2.0 & True 5/5 VL on Qwen4-35B**:
  - **Adaptive DFlash2 Verify Widths (`0019`, Upstream PR `#55442`, `--adaptive-verify-widths 4,6,8`)**: Live-verified on 1× RTX PRO 6000 (350 W, 0 errors): lifts DFlash2 `T=0` C16 to **`2,546.5 tok/s` (`+14.9%` vs static `B=8`)**, **`637.8 tok/s`** C1 coding / **`751.2 tok/s`** C1 math thinking (`accept_len=5.08`), `128K` needle HIT at **`24,405 tok/s` (`5.25 s`)**, `4.0M` NVFP4 KV, `21.8 GiB` free VRAM.
  - **DMTP (`0020`, Upstream PR `#55468`, `Native MTP T1 + Dual-Anchor DFlash2`)**: Live-verified on `Piggy12/Qwen4-35B-A3B-dmtp` (`quasar run qwen4-35b-dmtp`, 0 errors): **`556.3 tok/s`** C1 coding / **`583.9 tok/s`** C1 math thinking, `T=0.7` C16 **`1,955.8 tok/s`**, `3.26M` NVFP4 KV (`5.1 GiB` free VRAM), `128K` needle HIT (`18,790 tok/s`).
  - **Auto-Wired Qwen4-35B Multimodal Vision Chat Template (`cli.py`)**: Automatically resolves `<model_path>/tokenizer-compat/chat_template.jinja` so official `RadixArk/Qwen4-35B-A3B-NVFP4` passes **`5/5` functional + dual-color `vl_red_blue_png` (`R=red B=blue`, `0.262 s`)** out of the box.
- **Track B — Multi-Cloud 1-Click Templates & Community Hardware Leaderboard**:
  - Unified [docs/CLOUD_DEPLOY.md](CLOUD_DEPLOY.md) (Google Colab G4, RunPod, Vast.ai templates) + updated Colab notebook with Adaptive DFlash2 (`4,6,8`) & DMTP presets.
  - [docs/BENCHMARKS.md](BENCHMARKS.md) Community Hardware Leaderboard accepting PRs from `quasar bench --card` scorecards.

### `v0.18.0` — Automated GHCR Distribution, Dual-Arch `sm_120a+sm_121a` Fatbin, HiCache Prewarm & `quasar switch` *(Released)*
- **Track A**: Upstream `#55212` (`0021` HiCache TMA JIT background prewarm during weight load, `SGLANG_HICACHE_JIT_PREWARM=1`), `#55679` (`0022` SM121 / DGX Spark QSA KDA varlen fallback for Qwen4 8:1 GQA), and **`quasar switch`** (`quasar/runtime/switch.py`) 1-command live Docker container switcher.
- **Track B**: Automated GitHub Actions release pipeline (`.github/workflows/release.yml`) publishing **`ghcr.io/lesilva/quasar:latest`** + versioned tags and dual-arch **`sm_120a+sm_121a`** fatbin `qfuse_ext` Release assets (`docker compose up -d` now runs with zero local Docker build!).

### `v0.19.0` — SM120 B12x NVFP4 Prefill MoE (`29.1K tok/s`), MXFP8 PLE, `doctor --share` & Zero-Build GHCR Cloud Templates *(Released)*
- **Track A — Engine & Checkpoint Ecosystem**:
  - **FlashInfer B12x NVFP4 W4A4 Prefill MoE (`0023`, Upstream PR `#55522`, `--b12x-moe-min-tokens 256`)**: Captured directly inside Quasar's `[2048]` breakable prefill CUDA graph (`+0.04 GB` overhead, `21.4 GiB` free VRAM, 0 errors); live-verified on 1× RTX PRO 6000 (`350 W`) pushing **386K cold needle prefill to `29,114 tok/s` (`13.26 s`, `+30.1%` vs `22.4K`)**, C1 coding to **`640.7 tok/s`**, `T=0.7` C16 to **`2,338.8 tok/s` (`+27.6%`)**, and **5/5 PASS** (`vl_red_blue_png: R=red B=blue`, `0.200 s`). Kept opt-in (`0` default) matching upstream.
  - **Compressed-Tensors MXFP8 PLE Table (`0024`, Upstream PR `#47882`)**: Adds `Qwen4ExpMxfp8Embedding` (FP8 E4M3 + group-32 uint8 E8M0 scales) unlocking community `compressed-tensors` Qwen4 checkpoints alongside ModelOpt.
  - **Hardened Benign Needle Prompt (`bench.py`)**: Eliminates false-positive safety refusals on aligned checkpoints during long-context needle tests.
- **Track B — Diagnostics, Visual Scorecards & 10× Faster Release CI**:
  - **`quasar doctor --share`**: Outputs anonymized Markdown diagnostic reports (no hostnames/IPs/paths/API keys) for instant GitHub Issue triage.
  - **Zero-Build GHCR Templates ([docs/CLOUD_DEPLOY.md](CLOUD_DEPLOY.md)) + Embedded README SVG Scorecards (`assets/bench-card-*.svg`)**: Upgraded RunPod & Vast.ai templates to pull `ghcr.io/lesilva/quasar:latest` directly (~20 s boot) and added verified dark-mode SVG scorecards right at the top of `README.md` & `README.zh-CN.md`.
  - **Registry Build Cache (`.github/workflows/release.yml`)**: Switched Buildx cache from GHA cache to `ghcr.io/lesilva/quasar:buildcache` for rapid automated releases.

### `v0.19.1` — DFlash2 Draft KV Ring (`940 tok/s` & 8M KV / Qwen3.8 `2.15M KV` & `411 tok/s`), B12x Default for Qwen3.8+SM121, DFlash UAF Fix & Sub-Second L3 NVMe `fast_file` HiCache *(Released)*
- **Track A — Engine Deepening & Hardening (27 Verified Sequential Patches)**:
  - **DFlash2 Fixed Draft KV Ring + `trtllm_mha` (`0027` + auto-wiring in `cli.py`)**: Compresses DFlash2 draft KV from `12–38 GB` down to **`0.18 GB` (Qwen4) / `0.38 GB` (Qwen3.8)** (`~200×` VRAM reduction!), unlocking:
    - **Qwen4-35B `8,000,000` (`8M`) NVFP4 KV + Adaptive DFlash2 (`4,6,8`) + B12x** on 1× 96 GB PRO 6000 with **`19.6 GiB` free VRAM**, new all-time **`940.0 tok/s`** C1 math thinking (`+25%`), **`2,621.9 tok/s`** `T=0` C16, `146K` **`29,015 tok/s`**, `435K` **`27,349 tok/s`** (0 errors).
    - **Qwen3.8-Flash-Next (85B-A10B) `2,147,200` (`2.15M`) NVFP4 KV + Adaptive DFlash2 + B12x** (`mamba=32`, `2.79 GiB` free), lifting C1 coding to **`411.4 tok/s` (`+20%`)**, C1 math to **`341.9 tok/s` (`+19%`)**, `146K` **`14,014 tok/s`** (0 errors).
  - **Generalized B12x NVFP4 Prefill MoE Default ON (`0023`, `min_tokens=256`)**: Extended with zero-copy MMA scale views to Qwen3.8 (`E=512, top_k=10, H=2560, I=640`) and SM121 (`GB10`). Also verified `chunk=2048` vs `4096` vs `8192` up to `579K` tokens (`100%` HIT, `0` errors) and **Qwen3.8 NextN `2,079,744` (`2.08M`) KV** (`mamba=32, mem=0.972`).
  - **Critical Upstream Bugfix — DFlash Aux CUDA Graph Use-After-Free (`0025`)**: Pre-sizes and freezes `FusedKVMaterializeHelper` workspace pointers before `DFlashAuxGraphRunner.capture()`, eliminating `CUDA_ERROR_ILLEGAL_ADDRESS` on `cuGraphLaunch` during long-context DFlash2 decode under `expandable_segments:True`.
  - **L3 PCIe Gen5 NVMe `fast_file` HiCache for Hybrid Mamba+PLE Models (`0026` + `libssl-dev` in `Dockerfile`)**: Keeps zero-copy `direct_io=True` for NVFP4 KV/indexer/draft while falling back gracefully for Mamba+PLE side states; verified **`146K` L2 DRAM `0.431 s` (`339K tok/s`)** and **pure L3 NVMe cold restore after full container restart in `0.898 s` (`162.6K tok/s`, `99.97%` cache hit, `0` errors)**.

### `v0.19.2` — First `1,000+ tok/s` Single-Stream Decode (`1,028.3 tok/s`) & SM120 In-Place FP4 Tile-Union QSA Prefill (`+36%` @ 36K) *(Released)*
- **Track A — SM12x CUDA Kernel Fusion Wave (29 Verified Sequential Patches)**:
  - **DFlash2 CUDA Fused Grouped-Conv + Add-RMSNorm & Lazy Candidate Selector (`0028`, Upstream PR `#55399`)**: Eliminates small-kernel launch overhead in DFlash2 draft steps. Live-verified on 1× RTX PRO 6000 (350 W, 0 errors):
    - **Qwen4-35B `8.0M` NVFP4 KV + Adaptive DFlash2 Ring**: Breaks the **`1,000 tok/s` single-stream barrier** at **`1,028.3 tok/s`** C1 math (`+9.4%` vs `v0.19.1`'s `940.0`) and **`649.3 tok/s`** C1 coding (`+8.3%`), with `19.4 GiB` free VRAM.
    - **Qwen3.8-Flash-Next (85B-A10B) + Adaptive DFlash2 Ring**: Lifts C1 math to **`399.2 tok/s` (`+16.8%`!)**, C1 coding to **`419.0 tok/s`**, and `T=0.7` C8 to **`704.8 tok/s` (`+15.3%`)**.
  - **SM120/SM121 In-Place FP4-Pool Tile-Union QSA Sparse Prefill (`0029`, Upstream PR `#55960`)**: Wired directly into Quasar's `0004` NVFP4 KV pool with cached per-layer global scales (zero GPU-CPU sync per layer). Apples-to-apples A/B on Qwen4-35B (`8.0M` NVFP4 KV) vs Quasar's FP8 TileLang QSA prefill: **36K `23,092 → 31,071 tok/s` (`+34.5%`, `31,456` FP8-PV `+36.2%`)**, **146K `25,987 → 27,809 tok/s` (`+7.0%`, `28,201` FP8-PV `+8.5%`)**, **246K `26,239 → 27,980 tok/s` (`+6.6%`, `28,358` FP8-PV `+8.1%`)**, with 100% needle HITs (36K/146K/246K/435K) and safe auto-skip on Qwen3.8 (`HQ=24`).

### `v0.19.7` — DFlash2 5-Layer SM120 Online Rowwise-FP8 (`0030`), Cold-L2 `DP4A T<=12` Fix & Community UX *(Released)*
- **DFlash2 Draft Backbone Online Rowwise-FP8 (`0030`, `sm120_online_fp8.py`, `wide_gemm.py`)**: Quantizes eligible BF16 dense linears in `DFlashDraftModel.layers` (`~675 MB → ~337 MB`, excluding `qkv_proj` so fused context-KV slicing stays intact) with cold-L2-swept SM120 `wide_gemm` configs (`1.17×–2.20×` across `M=8..64`).
- **Cold-L2 `qf_moe` DP4A vs TC Crossover Fix (`moe.py`)**: Raised Qwen4-35B `TP=1` DP4A threshold from `T <= 5` → **`T <= 12`** (`tc_min_t = 13`) after 200 MB cold-L2 microbenchmarking proved DP4A saves **`-0.408 ms`** across 40 layers at `T=8`.
- **Verified Live Gains (1× RTX PRO 6000, 350 W, `8.0M` KV, `5/5` PASS, `0` errors)**: C1 `ITL p95` `6.27 → 5.86 ms`, `C4 T=0.0` `1,019 → 1,086 tok/s` (`+6.6%`), **`C16 T=0.0` all-time SSE record `2,394.3 tok/s`** (`+37.8%` vs latest Basalt `main`, `4.0×` lower TTFT), `C4 T=0.7` `845 → 893 tok/s` (`+5.7%`), `C8 T=0.7` `1,382 → 1,455 tok/s` (`+5.3%`), `C16 T=0.7` **`2,188.6 tok/s`** (`4.3×` lower TTFT), `+170–340 MB` extra free VRAM (`19.75 GB` free).
- **Community PR #1 UX Upgrades**: Added live **`Mamba Slots`** utilization bar to `quasar top`, `--restart` policy override to `quasar switch`, and dynamic version tagging to `scripts/build-image.sh`; merged community RTX PRO 5000 48 GB (`48g` tier) scorecard (#1).

### `v0.19.6` — `0.18 GB` DFlash2 Ring + L3 NVMe HiCache Coexistence, 1M FP4 QSA Prefill & `24.2 s` Warm Startup *(Released)*
- **Track 3 — `0.18 GB` DFlash2 Draft KV Ring + L3 NVMe `fast_file` HiCache Coexistence (`cli.py`)**: Removed mutual exclusion between `--hicache-nvme`/`--hicache-size` and the `0.18 GB` DFlash2 Draft KV Ring. Live 2-phase cold-restart verification on 1× RTX PRO 6000 (`8.0M` GPU NVFP4 KV + `20.20 GB` free VRAM + `17.96 GB` L2 DRAM + L3 NVMe `fast_file`): Turn-2 `128K` L1/L2 hit in `0.213 s` (`99.96%` cached, `452.4 tok/s`), followed by full container cold restart restoring flushed prefix pages from L3 NVMe and answering the exact needle at **`464.3 tok/s`** DFlash2 decode (`0` errors).
- **Track 4A — 1M SM120 In-Place FP4 Tile-Union QSA Prefill (`0029`)**: Raised `MAX_CONTEXT_TOKENS` from `262,144` → **`1,048,576`** (override via `QUASAR_QSA_FP4_PREFILL_MAX_CTX`). Live-verified on two diverse non-repetitive **438K-token** needles (`cached=0`, `depth=50%`, `100%` HIT, `0` errors) at **`25,344.4 tok/s`** steady-state prefill (`TTFT=17.283 s`, `TPOT=3.42 ms` @ 438K context).
- **Track 4B — Persistent Cache Auto-Wiring & Streamlined Decode Graph Buckets (`cli.py`, `switch.py`)**: Auto-wires `SGLANG_CACHE_DIR`, `TRITON_CACHE_DIR`, `TILELANG_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, and `TORCH_EXTENSIONS_DIR` from `XDG_CACHE_HOME` and trims decode CUDA graph buckets to `[1,2,4,6,8,12,16]`. Cuts `Qwen4-35B` (`8.0M` KV + Adaptive DFlash2) restart from `~124 s` down to **`24.19 s` engine startup** (`cuda_graph`: `18.51 s → 3.01 s`, **`6.1×` faster**) and **`44 s` full `docker restart` + `/health`** (`~34 s` clean start), `19.58 GB` free VRAM.

### `v0.19.5` — Generalized SM120 FP4 TC MoE (`TP > 1` Unlock) & DFlash2 Step Optimization *(Released)*
- **Track 1 — C1 Single-Stream Decode Profiling & Runtime Opts (`moe.py`, `cli.py`)**: Verified via timeline/kernel profiling that SGLang's overlap scheduler hides 100% of CPU overhead (`3.79 ms CPU < 5.9 ms GPU`) at C1 DFlash2 (`bs=1, K=8`); lowered `qf_moe_tc` threshold (`T >= 6` Qwen4, `T >= 1` Qwen3.8 & generic/`TP>1`) and wired built-in DFlash2 commit-metadata / L2-prefetch / batched-small-copy / freeze-env-reads flags (`itl_p50` `~6.00 → 5.74–5.88 ms`, C16 ITL p95 `14.60 ms`, `5/5` + 128K needle HIT `28,649 tok/s`). Honestly pruned global `replayssm_spec_fold` after A/B showed native verify is already `1.7–7.4 us/layer` at `B=1..8`.
- **Track 2 — Arbitrary-Shape SM120 FP4 TC MoE + `TP > 1` Unlock (`qf_moe_tc.cu`, `bind.cpp`, `moe.py`, `0001`)**: Removed dual-model hardcoding `(2560,640,10)` / `(2048,512,8)` and the `TP=1` gate; added `k % 128 == 64` single-`k64` MMA tail, widened `tile_desc` (`E <= 1024`), dynamic grow-only workspace, and `1 <= top_k <= 32`. Live-verified **100.0% bit-exact (`cos=1.000000, relL2=0.00000`)** vs FlashInfer CUTLASS across 8 shapes (`TP=1/2/4/8`, `E=128..1024`, `K=8..16`) at **`1.31×–4.47×` kernel speedup** (`3.97×` on `Qwen3.8 TP=2`, `4.47×` on `E=1024, K=16, TP=2`). Also fixed nested ModelOpt `quantized_layers` detection in `detect_quantization()`.

### `v0.19.4` — P0 Cross-Arch Hardening, Generic Models, Dead-Code Purge & True-Streaming Blind Benchmark *(Released)*
- **Critical P0 Cross-Arch Crash Fix (`SM121 / SM100 / SM90`)**: Fixed unconditional `QUASAR_ONLINE_FP8=1` / `SGLANG_SM120_ONLINE_MXFP8=true` startup crash (`RuntimeError: requires exactly SM120`) across `sm120_online_fp8.py`, `0005`, `Dockerfile`, `hardware.py` (`is_sm120` vs `is_sm12x`), and `cli.py`. SM121 (DGX Spark), SM100 (B200), and SM90 (H100) now fall back cleanly without raising.
- **Generic Model & Auto-Quantization Support (`cli.py` + `hardware.py`)**: Added `generic` (Llama / DeepSeek / Gemma / Qwen3 / BF16 / FP8) and `qwen4-generic` (arbitrary future Qwen4 widths) profiles + `detect_quantization()` so `quasar serve` no longer forces `--quantization modelopt_fp4` or Qwen-hybrid flags on non-Qwen models.
- **Focused Engine Cleanup**: Removed experimental `quasar ui` and 7 zero-reference dead files (`block_verify.py`, `gdn_prep.py`, `qf_gemv.cu`, `boot/sitecustomize.py`, `runtime/qfuse/*`), added missing `libssl-dev` to `scripts/install-native.sh`, and documented `optional-dependencies` in `pyproject.toml`.
- **True SSE Streaming `quasar bench` & Three-Way Blind Head-to-Head ([docs/BENCHMARKS.md](BENCHMARKS.md))**: Rewrote `bench.py` to measure genuine SSE TTFT / TPOT p50 / ITL p95·p99 / pure decode tok/s with diverse non-repetitive haystacks, and ran a same-GPU (`RTX PRO 6000, 350 W`) three-way blind test of **Quasar vs Basalt `v0.7.1` vs Stock SGLang**.
- **Remaining Architectural Constraints (Tracked for `v0.20.0`)**:
  - 29-patch stack on `sglang@3f85a4d3` (`qwen4_exp.py` modified across multiple patches; `#55896`/`#55971` queued for upstream `main` rebase).
  - Single-rank SM120 DP4A `qf_moe` (`T <= 5`) and `hc_mix2` boundary fusion fall back cleanly to generalized `qf_moe_tc` / FlashInfer when `TP > 1` or on non-Qwen dimensions (generalized `qf_moe_tc` now covers `T >= 1` for all `H%128==0, I%64==0, TP>=1` since `v0.19.5`!).

### `v0.19.3` — 1-Flag `--hicache-nvme` & Mid-VRAM DFlash2 Ring GPUs *(Released)*
- **Track A — 1-Flag L3 NVMe Persistence & Mid-VRAM DFlash2 Ring Unlock**:
  - **First-Class `--hicache-nvme <dir>` Across `serve` / `run` / `switch`**: Automatically configures `--enable-hierarchical-cache`, L2 DRAM (`20 GB` default), `--hicache-write-policy write_through`, and zero-copy `fast_file` NVMe persistence (`read_workers=8`, `enable_metadata_cache=true`, container mount `/hicache-nvme`), while automatically suppressing Draft KV Ring to avoid HiCache conflicts.
  - **New 1-Command Presets & Mid-VRAM DFlash2 Ring Sizing**: Added `qwen4-35b-8m-dflash` (8M KV + Adaptive DFlash2 Ring) and `qwen38-dflash` (`mamba=32, mem=0.945`, 2.15M KV), removed the legacy `0.88` clamp on `qwen4-35b-dflash`, and unlocked **RTX 5090 (32 GB) / PRO 5000 (48/72 GB) / PRO 6000D (84 GB) / Colab G4** for full `bs=8` `0.18 GB` DFlash2 Ring in `hardware.py`, [docs/HARDWARE.md](HARDWARE.md), [docs/CLOUD_DEPLOY.md](CLOUD_DEPLOY.md), and [notebooks/Quasar_Colab_G4.ipynb](../notebooks/Quasar_Colab_G4.ipynb).
  - *(Note: upstream `#55896` `--hicache-mamba-dtype int8` and `#55971` Mamba restore barrier target post-`3f85a4d3` refactored `mem_cache/kv/layout` and are queued cleanly for `v0.20.0` rebase; experimental `quasar ui` was removed in `v0.19.4` to keep Quasar laser-focused on inference engine quality.)*

### `v0.19.8` — Fused `G1+SwiGLU+Quant2` SM120 FP4 TC MoE, Dynamic Context-Union FR-Spec Ring & `12M` KV Profile *(Released)*
- **Fused `G1 + SwiGLU + QuantAct2` SM120 FP4 TC MoE (`qf_moe_tc.cu`, `moe.py`)**: Single 4-warp `kTileI=64` kernel eliminating the `w13_out` BF16 global round-trip, `swiglu_quant_act2_tc_kernel` launch, and 2× `A_acts` reads. Verified **100.00% bit-exact (`max_diff=0.000000`)** across 6 shapes with **`1.06×–1.10×` cold-L2 speedups (`-0.287 to -0.614 ms/40L`)** and lowered `DP4A` crossover to `T <= 8` (`tc_min_t = 9`).
- **Dynamic Context-Union FR-Spec GPU Ring (`frspec_ring.py`, `wide_gemm.py`, `0031`)**: Keeps the DFlash2 draft head at a CUDA-graph-static **`99,328`-row** shape (`98,304` base + `1,024` FIFO tail slots) while scattering unseen active prompt/output tokens in-place via zero-copy `uint8` `index_copy_` with zero GPU→CPU sync. Eliminates static 96K chain breaks while keeping steady-state `C16 ITL95 = 15.0 ms`.
- **DFlash2 `fc` Online Rowwise-FP8 (`0031`) & `--profile qwen4-35b-12m` (`hardware.py`, `cli.py`, `switch.py`)**: Extends SM120 online rowwise-FP8 to `DFlashDraftModel.fc` (`42 MB → 21 MB`) and adds `12M` NVFP4 KV profile (`qwen4-35b-12m` / `qwen4-35b-12m-dflash`). *(Note: `#55476` was skipped after live profiling confirmed `0028`'s `lazy_selector_walk_triton` already bypasses `build_lattice` in a single Triton launch.)*
- **Verified Live Gains (1× RTX PRO 6000, 350 W, `5/5` PASS, `0` errors)**:
  - **`Qwen4-35B-A3B` (`8.0M` KV)**: C1 deterministic **`struct_json` breaks 1K at `1,025.0 tok/s` (`0.98 ms` TPOT, `+15.7%`)**, **`coding` `601–695 tok/s` (`+9%–+25.6%`)**, **3-prompt avg `661–693 tok/s` (tied w/ Basalt `nvfp4`)**; **all-time SSE records** **`C16 T=0.0 = 2,443.2 tok/s`** (`TPOT 5.58 ms`, `ITL95 15.02 ms`, **`+40.6%`** vs Basalt `main`, `4.7×` lower TTFT) and **`C16 T=0.7 = 2,264.6 tok/s`** (`TTFT 121.1 ms`, `ITL95 16.00 ms`, **`+32.7%–+35.0%`** vs Basalt `main`); `128K` (`28.9K`) & `438K` (`25.2K`, `1.69 ms` TPOT) HIT; **`20.18 GB` free VRAM** (`+430 MB`).
  - **`Qwen3.8 Flash-Next` (`85B-A10B`, `524K YaRN ×2`, Adaptive DFlash2 Ring + `mixed-96k.pt`)**: Unlocks **full `C16` concurrency (`mamba=64, max_running=16, 1.70M KV`, `3.09 GiB` free VRAM)** with zero queuing (`C16 TTFT p95`: `3,516 ms → 276 ms`, **`12.7×` lower!**), **`C1 coding 534.9 tok/s` (`+27.7%` vs `v0.19.2`)**, **`C1 struct_json 632.9 tok/s` (`1.58 ms` TPOT)**, **`C8 T=0.0 814.5 tok/s`**, **`C16 T=0.0 1,142.9 tok/s`**, **`C16 T=0.7 1,132.7 tok/s`** (beats NEXTN 256-tok `1,045.3`!), and `128K` (`12.0K`) / `438K` (`11.4K`, **`2.70 ms` TPOT = `370 tok/s` @ 438K**) HIT. Now wired as default `quasar switch qwen38-dflash`.

### `v0.19.9` — `Qwen3.8 Flash-Next` Cold-L2 `H=2560` + `M=96/128` Wave, Full `C16` Preset & Day-0 `quasar tune-gemm` *(Released)*
- **1. Full `H=2560` + `M=96/128` Cold-L2 SM120 `wide_gemm.py` Sweep**: Added explicit `96` and `128` buckets to `wide_gemm.m_bucket()` and 200 MB cold-L2 tuned configs across all `Qwen3.8 Flash-Next` dense backbone + 5-layer DFlash2 draft shapes (`down_proj` **`2.18×`**, `fc` **`2.07×`**, `o_proj` **`1.87×`**, `attn qkv M=96` **`1.72×`**, `shared 640×2560` **`1.60×`**, `lm_head M=48/128` **`1.38×/1.18×`**).
- **2. Day-0 Automated Cold-L2 Autotuner (`quasar tune-gemm`, `tune_gemm.py`, `cli.py`)**: Extracts all dense + DFlash2 `(N, K)` shapes from any HF `config.json` (ready for Day-0 **`Qwen4 Flash-Next`** bringup) and runs a 60-second 200 MB cold-L2 SM120 sweep across `M ∈ {32, 48, 64, 96, 128}`.
- **3. `qf_moe_tc` `MAX_T=128` Opt-In Capability & Honest Skewed-Routing A/B (`qf_moe_tc.cu`, `moe.py`)**: Extended kernel capacity to `T <= 128` (100.00% bit-exact, `1.11×–1.20×` under uniform routing); live skewed-routing `Qwen3.8 C16` A/B proved default `QUASAR_MOE_TC_MAX_T=64` saves **`-7.4 ms` `ITL p95`** (`38.90 → 31.53 ms`) over `128` because CUTLASS large-M tiles avoid re-reading hot experts, so `64` stays default with `128` opt-in. *(Naive 2-pass `HQ=24` `0029` was honestly pruned after live A/B showed `0.50×–0.63×` vs TileLang FP8 QSA; native 1-pass `kGRP=12` queued for `v0.19.10`.)*
- **4. Full `C16` Default `qwen38-dflash` Preset (`switch.py`, `hardware.py`)**: Upgraded `quasar switch qwen38-dflash` to `1.70M NVFP4 KV + mamba=64 + max_running=16 + dflash_block_size=8` (`3.08 GiB` free VRAM, `0` errors).
- **Verified Live Gains on `Qwen3.8 Flash-Next` (`85B-A10B`, 1× RTX PRO 6000, 350 W, `1.70M` KV, `C16`, `5/5` PASS, `0` errors)**: **`C1 struct_json 671.6 tok/s` (`1.49 ms` TPOT)**, **`C1` bench `+16.4%` (`271.7 tok/s`)**, **`C4 T=0.0 +14.5%` (`546.4 tok/s`)**, **`C4 T=0.7 +15.9%` (`542.2 tok/s`)**, **`C8 T=0.7 +8.2%` (`766.9 tok/s`)**, **`C16 T=0.0 1,177.4 tok/s` (`ITL95 31.53 ms`, `TTFT 273.8 ms`)**, **`128K` / `438K` HIT (`2.64–2.66 ms` TPOT = `376–379 tok/s`!)**.

### `v0.19.10` — `Qwen3.8` `14.3K` `chunk=4096` Prefill, `CLOCK-2` FR-Spec Ring, Mamba Prompt-End Checkpoint (`0032`), `384 ms` NVML Wrapper, `bench --suite agent` & Teacher-Forced `eval-kl` *(Released)*
Executed 5 parallel research & engineering tracks while waiting cleanly for `v0.20.0` upstream triggers:
- **Track 1 — Speculative Decoding & Multi-Turn Mamba (`0032`, `frspec_ring.py`, `cli.py`)**:
  - **Mamba Prompt-End Level-2 Checkpoint (`0032`, Upstream PR `#55555` backport, `--mamba-prompt-end-checkpoint`)**: Enables `--hybrid-cache-checkpoints-level 2 --enable-hybrid-cache-prompt-end-checkpoint` so multi-turn coding/agent sessions preserve exact prompt-end recurrent states without intermediate prefill chunks thrashing Mamba pools (`mamba=32/64`).
  - **Scan-Resistant `CLOCK-2` Dynamic FR-Spec Ring (`frspec_ring.py`)**: Upgraded FIFO tail ring to 2-bit Second-Chance Clock (`ref=3` pinned decode tokens vs `ref=1` prefill tokens) + preallocated pinned CPU staging buffers so concurrent 2K/4K prefills cannot evict active decode vocabulary.
  - **DFlash2 `block_size=12` + Adaptive Verify `4,6,8,12` Verified Live**: Confirmed zero-code-change runtime support on `Qwen3.8 Flash-Next` (`85B-A10B`, 1× RTX PRO 6000 350 W): lifts **`C1 struct_json` to `805.7 tok/s` (`1.24 ms` TPOT, `+20.0%` vs `671.6` at `B=8`!)** (`accept_len=7.80`, offsets 8–11 holding `78%–92%` conditional acceptance) and **`C4 T=0.0` to `569.5 tok/s` (`+4.2%`)** as an opt-in power-user flag (`--dflash-block-size 12 --adaptive-verify-widths 4,6,8,12`).
- **Track 2 — `Qwen3.8` Complete Prefill Anatomy & `chunk=4096` (`+19.4%`) (`switch.py`)**:
  - Cold-L2 200 MB SM120 breakdown of `Qwen3.8` (`T=2048`, `~167 ms`): `B12x` NVFP4 MoE (48L) = `56.8 ms` (`34.0%`, drops **`-34.1%`/tok** at `T=4096` & **`-52.8%`/tok** at `T=8192`), Dense BF16 (48L) = `32.05 ms` (`19.2%`, `-7.3%`/tok at `T=4096`), TileLang FP8 QSA (12L) = `14.6 ms` (`8.7%`), FlashInfer SM120 GDN (36L) = `7.0 ms` (`4.2%`, `-24.6%`/tok at `T=4096`).
  - **Live `chunk=4096` Verification (`qwen38-dflash` new default)**: `183,938`-token needle prefill jumped to **`14,327 tok/s` (`12.84 s`, `+19.4%` vs `12.0K` @ `chunk=2048`)** and `471,520`-token needle (`90%` of 512K context) hit **`13,094 tok/s` (`36.01 s`)** with `100%` HIT, `1.93 GiB` free VRAM (`1.70M KV + mamba=64 + C16`), and zero decode regression.
- **Track 3 — Startup Latency Audit & Zero-Torch NVML Wrapper (`hardware.py`, `cli.py`)**:
  - Replaced `import torch` + throwaway CUDA context inside `quasar serve` wrapper with zero-import `ctypes` `libnvidia-ml.so.1` (`~15 ms`) + `os.execvpe()`, slashing wrapper wall time (including `docker run`) to **`384 ms`** (`-3.5 to -4.5 s` saved on every boot + clean direct `SIGTERM` on `docker restart`).
  - Audited remaining startup breakdown (`Qwen3.8` 118 GB SSD/Host-PLE weight load = `85 s`; `Qwen4` warm engine = `24.2 s`), confirming `lm_head` + 97 HC FP8 quant already completes in `< 0.5 s`.
- **Track 4 — Isolated `FlashInfer v0.7.7rc2` vs `0.7.6.post1` SM120 Cold-L2 Probe**:
  - Live isolated container benchmark proved CuTe-DSL `b12x_moe_sm120a` and `CPDeltaRulePrefillSm120` emit **identical kernel hashes** and **0.0%–2.2% delta** on both `Qwen3.8` (`T=2048: 56.8 vs 56.7 ms`) and `Qwen4-35B` (`T=2048: 18.3 vs 18.3 ms`), while `flashinfer.megamoe` remains SM90-only. Empirically vindicates waiting for `FlashInfer 0.7.7` stable + SGLang `main` PRs before `v0.20.0`.
- **Track 5 — Multi-Turn Agent Benchmark & Teacher-Forced Logprobs KL Quality Gate (`bench.py`, `eval_kl.py`, `cli.py`)**:
  - **`quasar bench --suite agent`**: Deterministic 16K–19K shared-prefix multi-language repo (`Python`/`Rust`/`TS`) across `C4` & `C8` 3-turn SSE waves. Live on `Qwen3.8 Flash-Next v0.19.10`: **`C4` `5.10×` TTFT cache speedup** (`2,257 → 465 / 420 ms`, `426.3 tok/s`), **`C8` `3.88×` p50 / `4.17×` p95 TTFT speedup** (`1,806 → 498 / 435 ms`, **`608.2 tok/s`**), `ALL GATES PASSED`.
  - **`quasar eval-kl`**: Zero-dep teacher-forced (`/v1/completions` `echo=True, logprobs=5`, auto-falling back to `/v1/chat/completions`) 6-prompt multi-domain KL-divergence & Top-1 agreement gate. Live on `Qwen3.8 Flash-Next v0.19.10`: **6/6 PASS in 1.2 s**, **`95.83%` Top-1 agreement (`368/384`)**, **`Mean Sym-KL = 0.0175`** (`gate <= 0.05`).
- **Empirical SM120 Roofline Pruning (Also Verified & Locked)**:
  - Kept final 2 untuned `H=2560` `wide_gemm.py` shapes (`(10240, 2560)` **`1.35×`** @ `M=128`, `(2560, 2560)` **`1.22×–1.43×`**); honestly pruned `qf_moe_tc` `kMaxRows=16` (`0.96×–0.99×`), `6–8` blk/SM occupancy (`0.70×–0.88×`), 2-pass `HQ=24` `0029` (`0.50×–0.63×`), Host-PLE rewrite (already `0.53 ms`/48L async), and `ADAPTIVE_VERIFY_MAX_TOKENS=64`.

### `v0.19.11` — AOT Generalized `ZenMoE-SM120` In-Place Prefill (`15.4K` @ 184K / `14.7K` @ 471K), QSA Fused Output Gate (`0033`), `install-native.sh` ABI Fix & `quasar doctor` Stack Audit *(Released)*
- **1. Generalized AOT `ZenMoE-SM120` In-Place NVFP4 SwiGLU Prefill (`qf_moe_zen_prefill.cu`, `bind.cpp`, `moe.py`, `0023`)**:
  - Generalized upstream SGLang PR `#56196` from hardcoded `(E=256, K=8, H=2048, I=512)` to support BOTH **`Qwen3.8 Flash-Next` (`E=512, K=10, H=2560, I=640`)** and **`Qwen4-35B` (`E=256, K=8, H=2048, I=512`)** (including `[E]` per-expert `gs1/gs2`, auto `BM64/BM128` selection, and persistent CUDA-graph-safe grow-only workspace), AOT-compiled directly into `qfuse_ext.so` (`sm_120a+sm_121a`).
  - **200 MiB Cold-L2 Kernel Benchmarks (1× RTX PRO 6000, zero weight duplication)**:
    - **`Qwen3.8 Flash-Next`**: Uniform `1.18×` @ `2048`, **`1.27×` @ `4096` (`-18.2 ms/48L`)**, **`1.49×` @ `8192` (`-49.4 ms/48L`)**; Zipf-skewed `1.18×` @ `2048`, **`1.33×` @ `4096` (`-22.7 ms/48L`)**, **`1.42×` @ `8192`** vs FlashInfer `B12x`!
    - **`Qwen4-35B`**: Uniform **`1.14×`** @ `4096` (`1.47×` vs CUTLASS); Zipf-skewed `1.07×–1.14×` @ `4096–8192` (`1.80×–2.19×` vs CUTLASS).
    - **Accuracy**: Parity on normal activations (`cos=0.9866`) and **4.7× better than CUTLASS/B12x under 2% 10× outliers** (`rel=16.08%` vs `75.82%`; optional `QUASAR_ZEN_PREFILL_MOE=2` ZenMargin 2L achieves `rel=1.58%, cos=0.99988`).
  - Automatically skips `B12x` duplicate scale/workspace init (`0023`), reclaiming `+282 MiB` live free VRAM and cutting `chunk=4096` prefill graph capture to **`3.25 s`**.
- **2. Verified Live End-to-End Gains on `Qwen3.8 Flash-Next` (`85B-A10B`, 1× RTX PRO 6000 350 W, `1.70M KV + mamba=64 + C16 + chunk=4096`)**:
  - **184K Cold Needle**: **`15,392 tok/s` (`11.95 s`, HIT)** — **`+28.3%` vs `v0.19.9`** (`+7.4%` vs `v0.19.10`).
  - **471K Cold Needle (`471,520 tokens`, 90% of 512K ctx)**: **`14,686 tok/s` (`32.11 s`, `-3.90 s`, HIT)** — **`+28.8%` vs `v0.19.9`** (`+12.2%` vs `v0.19.10`!).
  - **`quasar bench --suite agent` (19K shared prefix, C4 & C8, 3 turns)**: `C4` Turn-1 Cold TTFT **`2,257 → 1,518 ms` (`-32.7%`!)**, Turn-2/3 **`414 / 376 ms`** (`4.03×` speedup); `C8` Turn-1/2/3 **`1,648 / 460 / 384 ms`** (**`610.3 tok/s`** agg), `ALL GATES PASSED`.
  - **Quality & Safety**: **`5/5` Functional/VL/Anthropic PASS** (`vl_red_blue_png 0.202 s`), Teacher-Forced **`quasar eval-kl` 6/6 PASS (`96.09%` Top-1 agreement `369/384`, `Mean Sym-KL = 0.0163`)**, `2,209 MiB` free VRAM, `0` errors.
- **3. QSA Fused Output Gate (`0033`, Upstream PR `#55680`), Native Installer ABI Fix & `quasar doctor` Hardening**:
  - Backported `#55680` as `0033-quasar-qsa-fused-output-gate.patch` (all 33 sequential patches verified) and cleaned up stale `0005` `1..64` log message (`0009` already unlocks `M <= 128`).
  - Fixed critical `scripts/install-native.sh` bug (inspired by community PR `#2`) that hardcoded stale `QUASAR_RELEASE_TAG=v0.19.4` (incompatible 1-arg `nvfp4_moe_tc_prealloc` ABI); now auto-resolves release tag from `quasar.__version__`, supports both AOT `.so` asset naming patterns, and re-pins `flashinfer-cubin` + verifies installed `flashinfer-python` version.
  - Upgraded `quasar doctor` (`hardware.py`) with zero-import `importlib.metadata` stack version reporting and explicit `[WARN]` checks for `flashinfer < 0.7.6`, missing/mismatched `flashinfer-jit-cache`, and missing `qfuse_ext.so`.
- **4. Honest A/B Pruning & `FlashInfer v0.7.8rc1` Isolated Probe**:
  - **Pruned `DFlash2 B=12` as default**: Live `quasar bench --suite quick` proved `B=12` (`4,6,8,12`) regresses open reasoning `C1` (`175.8` vs `271.7`) and `C4` (`497.2` vs `546.4`) despite `+20%` on `struct_json` (`805.7 tok/s`), so `B=8` stays default (`B=12` remains opt-in).
  - **Verified `0032` (`--mamba-prompt-end-checkpoint`) @ `mamba=32`**: Reclaims `+2.73 GiB` VRAM (`4,657 MiB` free) while keeping T2/T3 agent TTFT at `484 / 417 ms` (`8.73×` speedup) and `C8 607.8 tok/s` (`ALL GATES PASSED`).
  - **Isolated `FlashInfer v0.7.8rc1` SM120 Probe**: Confirmed `B12x` and `GDN Prefill` remain `0.0%` changed vs `0.7.6.post1` while new SM120 modules (`specialized_moe_nvfp4_w4a16_sm120`, `mamba.specialized` `#9574`, `flashinfer.qsa` `#10402`, `moe_ep.MoEEpNosyncLayer` `#10367`) are now landing in `0.7.8rc1`.

### `v0.20.0` — Upstream SGLang `main` Rebase, Stable `FlashInfer 0.7.8` & Day-0 `Qwen4 Flash-Next` Launch Pack *(Waiting on Upstream Triggers)*
- **Start Triggers**: (1) **`FlashInfer 0.7.8` stable** release (currently `v0.7.8rc1` pre-release as of `2026-12-09`, replacing `0.7.7`), and (2) upstream `sgl-project/sglang` merging key open PRs (`#55182`, `#55896`, `#55971`, or Day-0 `Qwen4 Flash-Next` support).
- **Upstream Rebase & Patch Stack Slimming**: Rebase onto upstream `sgl-project/sglang@main` (which has already merged 10 SM120 PRs `#55370..#55377`, `#54948`, `#54533`, `#55540`, `#55674`), slimming our 33-patch stack back to Quasar's minimal SM12x core while unlocking `#55896` (`--hicache-mamba-dtype int8`, `+1.5–2 GB` extra VRAM on 85B+ Flash-Next), `#55971` (layer-wise Mamba restore barrier), `#55561` (unified L3 NVMe draft KV), `#56441` (online 4-bit NVFP4 Marlin draft `lm_head` for bandwidth-bound PRO 5000 / 5090 / GB10), and `#56524` (DMTP/MTP KV-only non-last-token fast path).
- **Stable `FlashInfer 0.7.8` (CUTLASS `4.9.0`)**: Integrate SM120 Mamba2 SSD chunk-scan prefill (`#9574`), SM12x `qsa_sparse_paged_attention` (`#10402`), widened pre-quantized CUTLASS MoE row expansion (`#10373`), SM120 W4A16 specialized MoE (`#9572`), and SM120 `nosync MegaMoE` (`#10367`).
- **Day-0 `Qwen4 Flash-Next` Readiness**: Combine zero-hardcode `qwen4-generic` detection, arbitrary-shape `qf_moe_tc` (`TP=1..8`), generalized `ZenMoE-SM120` prefill, `0024` MXFP8 PLE, `quasar tune-gemm`, and teacher-forced `quasar eval-kl` so `Qwen4 Flash-Next` launches at peak SM12x performance on Day 0.

### `v0.21` – `v0.25` — Expanded Single-Workstation Model Matrix, Self-Hosted GPU CI & Multi-GPU *(Planned / Multi-GPU Deferred)*
- **Expanded SM12x Model Ecosystem**: First-class tuned SM12x profiles (powered by `quasar tune-gemm` + zero-hardcode `qwen4-generic`/`generic` detection) for next-gen flagship **Qwen4 Flash-Next**, **Gemma 4**, **DeepSeek-V4.1-Flash** (DSA/MLA), **GLM-5.3-Flash**, and **Inkling-2-Mini**.
- **Self-Hosted Blackwell GPU CI**: Automated `quasar bench --compare` + KL-divergence regression gates on single-GPU RTX PRO 6000 / PRO 5000 / RTX 5090 hardware runners.
- **Multi-GPU Blackwell SM12x Scale-Out (`2×/4×/8×`) *(Deferred — Hardware / Community-Driven)***: Quasar already ships the generalized `TP > 1` `qf_moe_tc` foundation (`v0.19.5`, verified bit-exact on `TP=2/4/8` shapes) and `--tp N` auto-sizing (`hardware.py`). Further multi-GPU EP/GIN/Ring & fused TP DFlash2 work (`#55476`) is intentionally deferred until 2× SM12x hardware is available for real hardware verification or via community multi-GPU PR collaboration.

### `v0.30.0` — Next-Gen Multi-Agent Blackwell Inference Platform *(Vision)*
- **Speculative Decoding 3.0**: Concurrency-aware adaptive speculative router (DFlash2/DMTP + dynamic context-union FR-Spec at low concurrency ↔ tight adaptive verify / NEXTN / DSpark at high concurrency).
- **Heterogeneous SM12x PD Disaggregation & Shared L3 KV Fabric**: Split Prefill (`PRO 6000`) and Decode (`RTX 5090 / PRO 5000`) nodes across LAN workstations over a unified distributed L3 NVMe / RDMA NVFP4 KV pool.
- **Sub-10s Persistent Engine Snapshots**: Direct safetensors-to-FP8 streaming ingest + persistent CUDA-graph state to close the remaining cold-startup gap.
- **Agent-Native Scheduling Primitives**: Session-affinity radix/Mamba pinning (`x-claude-code-session-id` / `x-session-id`), interactive coding turn priority preemption, and zero-overhead structured-output grammar streaming.

### `v0.x` → `v1.0.0` — Deep Engine Maturity First *(No Rush to `1.0.0`)*
- Continue iterating rapidly on `0.x` while SM12x kernels, upstream SGLang rebase, FlashInfer `0.7.7+`, and next-gen models mature; freeze the `v1.0.0` CLI/preset/env contract only once the full multi-GPU SM12x stack is battle-tested.
