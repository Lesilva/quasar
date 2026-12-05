# Quasar Roadmap (`v0.8.0` → `v1.0.0`)

Quasar is an independent Apache-2.0 SM120 Blackwell single-GPU inference stack (`1× RTX PRO 6000 96 GB`, 350 W) built directly on upstream `sgl-project/sglang` + `FlashInfer`. Every milestone is gated on bit-exact/KL verification, `min_free_vram >= 1,024 MiB`, zero runtime errors, and honest A/B pruning.

## `v0.8.0` — DFlash2 Block-Diffusion Speculative Decoding
- **Parallel Block Drafting (`DFLASH`)**: First-class `--spec-algo dflash` + `--draft-model-path` support for `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`, 395M BF16, 1-pass parallel draft) and `incoai/Qwen3.8-Flash-Next-DFlash2` (`block_size=4`).
- **DFlash2 × 96K FR-Spec (`#55374`)**: Restrict DFlash2 candidate scoring to `--speculative-token-map` (`qwen4-mixed-96k.pt` / `mixed-96k.pt`), eliminating full 248K `lm_head` reads on every draft step.
- **DFlash2 Aux Draft-KV Graph Pre-Capture (`#55462`)**: Pre-capture decode aux draft-KV append graphs at startup.
- **Wide-Verify Extension (`T ≤ 128`)**: Ensure SM120 FP4 TC MoE (`qf_moe_tc`), `wide_gemm`, and `hc_mix_wide` scale cleanly across DFlash2 `block_size=8` multi-concurrency batches.
- **Drop-in Uncensored Qwen4-35B-A3B NVFP4**: Seamless support for `darrellbest/Qwen4-35B-A3B-Heretic-NVFP4` and `InterpreticAI/Qwen4-35B-A3B-Uncensored-v2-NVFP4`.

## `v0.9.0` — SM120 Deep Kernel Wave (GDN + FP8 HC Boundary + Prefill)
- **GDN Linear-Attention Verify & Prefill Fusion (`#55489`, `#55079`)**: CUDA verify conv, tiled ReplaySSM commit, and split-plane FlashInfer GDN prefill across the 75% linear-attention layers of Qwen3.8 and Qwen4.
- **Quasar Rowwise-FP8 HC Layer-Boundary Fusion (inspired by `#55378`)**: Fold `hc_combine` into the next layer's `hc_norm` and inject dots into `down_proj` with PDL weight prefetch on Quasar's half-bandwidth rowwise-FP8 HC weights.
- **SM120 QSA Sparse Prefill & MoE Finalize Audit (`#55377`, `#55496`, `#54948`)**: Microbenchmark and adopt winning kernels; include PLE offload abort safety fix (`#54948`).

## `v0.10.0` — Upstream Rebase, 8M KV Profile & Automated A/B Bench
- **Upstream SGLang Rebase & Patch Slimming**: Rebase to latest `sgl-project/sglang` `main`, retire upstreamed patches, and evaluate `FlashInfer 0.7.7`.
- **`--profile qwen4-35b-8m`**: Unlock **8,000,000 NVFP4 KV tokens** on 1× 96 GB for `Qwen4-35B-A3B` (8× concurrent 1M contexts / massive multi-agent prefix cache).
- **`quasar bench --compare baseline.json`**: Automated `+3%` adoption / `-5%` regression gate diffing in Markdown and JSON.

## `v1.0.0` — Distribution & Community Polish (Deferred until `v0.8–v0.10` stabilize)
- Prebuilt `ghcr.io/lesilva/quasar` SM120 images, `quasar doctor` / `quasar profile` / `quasar switch` CLI, and next-gen Qwen4 flagship MoE Day-0 profiles.
