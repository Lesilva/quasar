# Quasar Roadmap (`v0.8.0` → `v1.0.0`)

Quasar is an independent Apache-2.0 SM120 Blackwell single-GPU inference stack (`1× RTX PRO 6000 96 GB`, 350 W) built directly on upstream `sgl-project/sglang` + `FlashInfer`. Every milestone is gated on bit-exact/KL verification, `min_free_vram >= 1,024 MiB`, zero runtime errors, and honest A/B pruning.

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

## `v1.0.0` — Distribution & Community Polish (Deferred until `v0.8–v0.10` stabilize)
- Prebuilt `ghcr.io/lesilva/quasar` SM120 images, `quasar doctor` / `quasar profile` / `quasar switch` CLI, and next-gen Qwen4 flagship MoE Day-0 profiles.
