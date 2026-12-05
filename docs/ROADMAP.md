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

## `v0.13.0` — Upstream SGLang Rebase, FlashInfer `0.7.7` & HiCache Host-RAM NVFP4 KV
- **Upstream Rebase & Patch Slimming**: Rebase onto upstream `sgl-project/sglang` `main` once `#55182`/`#55370–#55378`/`#55489` merge, retiring upstreamed patches down to Quasar's minimal core set, and upgrade to stable `FlashInfer 0.7.7` (SM12x gathered-row NVFP4 GEMV `#9780` & widened CUTLASS NVFP4 MoE `#10373`).
- **HiCache Host-RAM NVFP4 KV Tiering (`#55481` `MHATokenToKVPoolFP4Host`)**: Unlocks ~15–20M additional persistent NVFP4 prefix-cache tokens in host RAM (`~70 GiB` idle RAM on `Qwen4-35B-A3B` with GPU-resident PLE).
- **Next-Gen Qwen4 Flagship MoE Day-0 Profile**: Single-GPU 96 GB NVFP4 + PLE-offload support for upcoming larger Qwen4 MoE releases.

## `v1.0.0` — Distribution & Community Polish (Deferred until `v0.11–v0.13` stabilize)
- Prebuilt `ghcr.io/lesilva/quasar` SM120 images, built-in `quasar doctor` / `quasar switch` CLI commands, and comprehensive SM120 tuning & benchmark documentation.
