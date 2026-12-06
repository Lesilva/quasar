# Quasar Roadmap (`v0.8.0` → `v1.0.0`)

Quasar is an independent Apache-2.0 SM120 Blackwell single-GPU inference stack (`1× RTX PRO 6000 96 GB`, 350 W) built directly on upstream `sgl-project/sglang` + `FlashInfer`. Every milestone is gated on bit-exact/KL verification, `min_free_vram >= 1,024 MiB`, zero runtime errors, and honest A/B pruning (`quasar bench --compare`).

## `v0.8.0` — DFlash2 Block-Diffusion Speculative Decoding *(Released)*
- **Parallel Block Drafting (`DFLASH`)**: First-class `--spec-algo dflash` + `--draft-model-path` support for `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`, 395M BF16, 1-pass parallel draft) and `incoai/Qwen3.8-Flash-Next-DFlash2` (`block_size=4`).
- **DFlash2 × 96K FR-Spec (`0007` + `0008`)**: Restricts DFlash2 candidate scoring directly to Quasar's 96K rowwise-FP8 `lm_head` (**192 MB** vs 970 MB BF16) + dynamic QSA pending index-key ring for `block_size=8`.

## `v0.9.0` — SM120 Deep Kernel Wave *(Released)*
- **SM120 In-Place NVFP4 QSA Sparse Decode (`quasar/kernels/qsa_fp4_sparse_decode.py`, `0009`)**: Reads packed NVFP4 KV + scales directly in registers with algebraic `k_g`/`v_g` folding, PDL overlap, CUDA-graph workspace reuse, and empty-split skipping — saving `+240–910 MiB` VRAM, lifting Qwen3.8 110K decode by `+29.7%` (`395.7 tok/s`), and boosting Qwen4 DFlash2 C16 by `+19.7%` (`2,215.4 tok/s`).
- **Upstream `#54948` + `#55079` (`0010`)**: PLE abort prefetch cleanup (on) + split-plane GDN prefill fusion (opt-in default `0` after honest SM120 A/B).
- **Wide-Verify `M ≤ 128`**: Lifted online-FP8 linear `wide_gemm` cap in `qwen4_exp.py` from `64 → 128`.

## `v0.10.0` — 8M NVFP4 KV Profile, Automated A/B Bench & Upstream Audit *(Released)*
- **Upstream SGLang & FlashInfer Audit**: Audited `sgl-project/sglang` `main` and `FlashInfer` releases (`v0.7.6.post1` remains latest stable; `v0.7.7rc1` pre-release) — retained pinned zero-conflict `3f85a4d3` + `0.7.6.post1` base with all 10 sequential patches verified in CI.
- **`--profile qwen4-35b-8m`**: Unlocked **8,000,000 NVFP4 KV tokens** on 1× 96 GB for `Qwen4-35B-A3B` (`9,679 MiB` free VRAM even after 845K needle HIT at `19,944 tok/s`, 0 errors).
- **`quasar bench --compare baseline.json`**: Automated live & offline A/B diff engine enforcing functional/needle gates, `-5%` max single-metric regression, and geometric-mean adoption thresholds in Markdown and JSON.

## `v0.11.0` — GDN Linear-Attention Verify Wave & DFlash2 Pre-Captured Aux Graphs *(Released)*
- **SM120 GDN Verify `BV=8` Tiling + CUDA Verify Conv + Tiled ReplaySSM (`0011`, `#55370` + `#55489`)**: Lifted `Qwen3.8-524K` `T=0` C16 to **`1,770.0 tok/s`** (+24.7% vs v0.9.0) & C8 to `1,243.5` (+9.6%), and `Qwen4-35B` NEXTN to **`2,523.9 tok/s`** (`T=0.7` C16 **`2,498.9 tok/s`**).
- **DFlash2 Startup Pre-Captured Aux Draft-KV Graphs + Grammar Stream Flush (`0012`, `#55462` + `#55540`)**: Pre-captures all 9 decode-bucket aux graphs at startup (`SGLANG_OPT_DFLASH_AUX_GRAPH=1`, 0 errors), pushing `Qwen4-35B` DFlash2 to `T=0` C2 `853.2` / C8 `1,770.9` and `T=0.7` C4 `1,173.5` (+19.8%) / C16 `2,226.0` (+9.3%).
- **Uncensored `Qwen4-35B-A3B-Heretic-NVFP4` Audit**: Verified drop-in text/tool/Anthropic/DFlash2 compatibility (`accept_len 2.60–3.83`, 0 errors), while `quasar bench` caught broken vision alignment (`RGB -> Blue`) in the community Heretic checkpoint.

## `v0.12.0` — SM120 Rowwise-FP8 HC Boundary Fusion & Sparse Prefill CUDA *(Released)*
- **Quasar Rowwise-FP8 HC Layer-Boundary Fusion (`0013`, `hc_mix2_triton.py` + `hc_mix_wide.py`)**: Fuses deferred `hc_combine` + RMSNorm + 4-way `inject` dots directly in K0 registers for both `Qwen3.8` (`H=2560`) & `Qwen4-35B` (`H=2048`) across `M=1..64` (`cos=1.000000`, `1.17×–1.21×` faster), pushing `Qwen4-35B` DFlash2 C1 to **`532.8 tok/s`** / C4 `1,297.8` / `T=0.7` C8 `1,819.9`, NEXTN C16 to **`2,646.2 tok/s`**, and `Qwen3.8` `T=0.7` C16 to **`1,589.3 tok/s`**.
- **SM120 Native CUDA Sparse GQA Prefill & `tiny_gemm` Router (`0014`, `#55377` + `#55496` subset)**: Bit-identical (`max_diff=0.000000`) `1.51×–1.53×` faster SM120 sparse GQA prefill + PDL small-M BF16 router GEMM (`1 ≤ M ≤ 16`).
- **Dual-Color VL Gate (`vl_red_blue_png`) & `InterpreticAI` Uncensored Audit**: Hardened `quasar bench` to test both Red and Blue PNGs after RGB diagnostics revealed broken constant-color vision towers in both `Heretic-NVFP4` (`-> Blue`) and `InterpreticAI-Uncensored-v2-NVFP4` (`-> Red`).

## `v0.13.0` — Qwen3.8 1.71M GPU NVFP4 KV Pool, QSA/MTP Draft-Extend Opts & Host-RAM NVFP4 HiCache *(Released)*
- **Qwen3.8 GPU NVFP4 KV Pool → `1,714,240` Tokens (`+22.2%`, `0015` `#48252` + `#48258` + NVFP4 draft KV `inherit`)**: Offloads Qwen3.8 BF16 `embed_tokens` (`1.184 GiB`) to pinned host RAM, releases unused FlashInfer workspace (`384 MiB`), and inherits `nvfp4` for NEXTN draft KV (`-0.71 GB` draft CUDA graph memory via Quasar in-place NVFP4 decode) — delivering **1.71M GPU NVFP4 KV tokens** with **`1,897 MiB` free VRAM after 128K + 386K + 480K 3/3 needle HITs** and `0` errors.
- **QSA/MTP Selected-Row Draft-Extend & Split Prefill KV-Only (`0016` `#55533` + SM120 NVFP4 fix)**: Runs `DRAFT_EXTEND_V2` QSA/MLP only on `select_index` rows, fixes 3D reshape in `forward_kv_only()` for NVFP4 draft KV, and adds `rows` slicing to `qsa_fp4_sparse_decode`.
- **Host-RAM L2 NVFP4 KV HiCache (`0017` `#55481` `MHATokenToKVPoolFP4Host`, `--hicache-size <GB>`)**: Verified live on `Qwen4-35B-A3B` (`--hicache-size 32` → **`4,303,488` extra L2 Host-RAM NVFP4 KV tokens** + 93 Mamba states, `40,845 MiB` free VRAM, `T=0` C1 `439.3` / C3 **`1,017.6 tok/s`**, `128.6K` decode `467.8`, `0` errors).

## `v0.14.0` — Multi-GPU Hardware Auto-Sizing (`PRO 6000D` / `PRO 5000` / `5090` / `--tp N`), `quasar doctor` & `qwen38-flash-next` *(Released)*
- **Hardware Auto-Discovery & `quasar doctor` (`quasar/runtime/hardware.py`, `docs/HARDWARE.md`)**: Auto-detects GPU SKU/VRAM/SMs/UMA and auto-sizes PLE offload, token-embed offload, Mamba slots, concurrency, and `mem_fraction_static` across **RTX PRO 6000 (96 GB)**, **RTX PRO 6000D (84 GB, 156 SMs)**, **RTX PRO 5000 (72/48 GB)**, **RTX 5090/5090D (32 GB)**, **GB10 (128 GB UMA)**, and multi-GPU `--tp N`.
- **SM12x Multi-Arch Build & TP Portability**: `QUASAR_CUDA_ARCHS` (`12.0a` / `12.0a;12.1a` fatbin), SM12x/TP guards in `quasar/runtime/moe.py` & `hc_mix2_triton.py`, unified `scripts/serve.sh` (`--tp`, `--gpus`, `--gpu-tier`).
- **Model ID Standardization**: Renamed default Qwen3.8 served model ID from legacy `qwen38-exl3-ple8` to **`qwen38-flash-next`** (live-verified on `:30000`, `1,714,240` KV tokens, `quasar bench --suite long` ALL GATES PASSED, `1,981 MiB` free VRAM post-386K, `0` errors).

## `v0.15.0` — 1-Click Google Colab G4 (`RTX PRO 6000`), Zero-Docker Native Installer & Prebuilt SM120 Binary *(Released)*
- **1-Click Google Colab G4 Deployment (`notebooks/Quasar_Colab_G4.ipynb`, `docs/COLAB.md`)**: Interactive notebook targeting Colab G4 (`RTX PRO 6000 96 GB`, ~177 GB RAM, CUDA 13.0) with model/DFlash2/HiCache dropdowns, Google Drive autotune cache persistence, and authenticated Cloudflare/ngrok OpenAI & Anthropic API tunneling.
- **Zero-Docker Native Installer (`scripts/install-native.sh`) + Prebuilt SM120 Release Asset**: Isolated `uv` Python 3.12 install for Colab/RunPod/Vast.ai/bare-metal with SHA256-verified prebuilt `qfuse_ext.so` (~0.5 s download, zero `nvcc` compile wait).
- **Native Runtime Parity & Auth (`cli.py`, `bench.py`)**: Auto-populated SM12x runtime env defaults, `nvcc >= 12.8` JIT auto-guard, bundled `cu13` library path resolution, and `--api-key` / `--served-model-name` / `--token-map` CLI support.

## `v0.16.0` — Upstream SGLang Rebase, FlashInfer `0.7.7` & Next-Gen Qwen4 Day-0 Support
- **Upstream Rebase & Patch Slimming**: Rebase onto upstream `sgl-project/sglang` `main` once `#55182`/`#55370–#55378`/`#55481`/`#55489`/`#55533` merge, retiring upstreamed patches down to Quasar's minimal core set, and upgrade to stable `FlashInfer 0.7.7` (SM12x gathered-row NVFP4 GEMV `#9780` & widened CUTLASS NVFP4 MoE `#10373`).
- **Qwen4-35B Vision Chat Template & SM120 B12x MoE (`#55522`)**: Wire native `<|image_pad|>` vision chat template for `Qwen4-35B-A3B` checkpoints and evaluate FlashInfer B12x NVFP4 W4A4 prefill MoE once accuracy parity matures.
- **Next-Gen Qwen4 Flagship MoE Day-0 Profile**: Single- & multi-GPU Blackwell NVFP4 + PLE-offload + HiCache profile for upcoming larger Qwen4 MoE releases.

## `v1.0.0` — Distribution & Community Polish (Deferred until `v0.16.0` rebase stabilizes)
- Prebuilt `ghcr.io/lesilva/quasar` SM120 images, built-in `quasar doctor` / `quasar switch` CLI commands, and comprehensive SM120 tuning & benchmark documentation.
