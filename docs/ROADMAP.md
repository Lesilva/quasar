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

### `v0.16.0` — Viral UX, 1-Command Agent Ecosystem & Fast Cold-Disk Startup *(In Progress)*
- **Track A — Fast Startup (`0018`, Upstream PR `#55317`)**:
  - Background 8-thread local safetensors page-cache warmup (`checkpoint_warmup.py`), selective MTP draft shard filtering (`checkpoint_weight_filter`), O(1) Qwen4 expert-name matching, and 4 MiB chunked Marlin FP4 scale permutation — cutting cold-disk launch time by **2–3×** on Colab G4 and local workstations.
- **Track B — 1-Command Onboarding & Shareable Telemetry**:
  - **`quasar run <preset>`**: Ollama-style single-command launcher (`qwen4-35b`, `qwen4-35b-dflash`, `qwen4-35b-8m`, `qwen38`, or any HF `org/repo`) combining hardware auto-sizing, model/draft download, and serving.
  - **`quasar connect <client>`**: Ready-to-run config generator & launcher for `claude-code` (with `--exec`), `cursor`, `cline`, `open-webui`, `openai`, and `anthropic` — connects Google Colab G4 tunnels to Claude Code in 30 seconds.
  - **`quasar bench --card bench.svg` & `quasar card`**: Zero-dependency dark-mode SVG & Markdown hardware benchmark scorecards built for sharing on X, `r/LocalLLaMA`, and GitHub.
  - **`quasar top`**: Zero-dependency live ANSI terminal dashboard (tok/s sparkline, spec accept length, NVFP4 KV utilization bar, GPU power/temp/VRAM).
  - **`docker-compose.yml`** (1-command Quasar + Open WebUI) and bilingual **`README.zh-CN.md`** for the Chinese PRO 6000D / 5090D / Colab AI Ultra community.

### `v0.17.0` — Speculative Decoding 2.0 (DMTP + Adaptive DFlash2), Qwen4-35B Vision Fix & Cloud Templates *(Next)*
- **Track A — Speculative Decoding 2.0 & True 5/5 VL on Qwen4-35B**:
  - **DMTP (`Native MTP T1 + Dual-Anchor DFlash2`, Upstream PR `#55468`)**: Supports `Piggy12/Qwen4-35B-A3B-dmtp` (`accept_length ~4.55–4.76`), targeting **600+ tok/s** single-stream decode on 1× RTX PRO 6000.
  - **Adaptive DFlash2 Verify Widths (`D-cut`, Upstream PR `#55442`)**: Opt-in, training-free, strictly distribution-lossless dynamic verify width (`SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS`) eliminating DFlash2's `C8–C16` compute knee while staying 100% CUDA-graph compatible.
  - **Qwen4-35B Vision Chat Template Fix**: Ship native `<|image_pad|>` multimodal chat template override for official `RadixArk/Qwen4-35B-A3B-NVFP4` so dual-color `vl_red_blue_png` passes 5/5 out of the box.
- **Track B — Multi-Cloud 1-Click Templates & Community Hardware Leaderboard**:
  - 1-click **RunPod** & **Vast.ai** templates alongside Google Colab G4 (`docs/CLOUD_DEPLOY.md`), plus updated Colab notebook supporting DMTP and 1-command `quasar connect claude-code`.
  - Community Hardware Leaderboard (`docs/BENCHMARKS.md`) accepting PRs with `quasar bench --card` scorecards across PRO 6000, PRO 6000D, PRO 5000, RTX 5090, Colab G4, and GB10.

### `v0.18.0` — Automated GHCR Distribution, SM121 (`DGX Spark / GB10`) Prebuilt Binaries & HiCache Prewarm
- **Track A**: Upstream `#55212` (HiCache JIT prewarm during weight load), `#55679` (SM121 KDA varlen fallback + SM120 FP8 indexer), and `quasar switch` live model switching CLI.
- **Track B**: Automated GitHub Actions release pipeline publishing **`ghcr.io/lesilva/quasar:latest`** Docker images and dual-arch **`sm_120a` + `sm_121a`** prebuilt kernel Release assets (eliminating local Docker/CUDA builds completely).

### `v0.19.0` — Upstream SGLang `main` Rebase, Stable `FlashInfer 0.7.7` & Next-Gen Qwen4 Day-0
- **Track A**: Rebase onto upstream SGLang `main` once `#55182`/`#55371–#55378`/`#55481`/`#55489`/`#55533` merge (slimming the patch series down to Quasar's minimal SM12x core), upgrade to stable `FlashInfer 0.7.7`, benchmark `#55522` B12x NVFP4 W4A4 prefill MoE, and add Day-0 profiles for upcoming larger Qwen4 MoE releases.
- **Track B**: `quasar doctor --share` anonymized diagnostic bundle for 1-click bug reports.

### `v1.0.0` — Stable Public Milestone & Community Launch Kit
- Frozen CLI/preset/env stability contract, full verified multi-GPU hardware leaderboard, and public launch kit (benchmark cards, live `quasar top` demo recordings, and architecture write-up).
