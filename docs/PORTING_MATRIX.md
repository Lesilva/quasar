# Quasar Upstream Patch Matrix (`sgl-project/sglang@3f85a4d3`)

Pinned upstream base: `sgl-project/sglang@3f85a4d36a7c8ba06847b25a3ed042e4479e9699` + `CUDA 13.0.3` + `PyTorch 2.14.1+cu130` + `FlashInfer 0.7.6.post1` + `TileLang 0.1.12`. Every patch below is verified sequentially in GitHub Actions CI (`tests/test_quasar_repo.py`).

| Patch | Upstream PR / Source | Purpose | Default Status |
|---|---|---|---|
| `0001-quasar-sm120-gated-fp4-moe.patch` | Quasar native (`quasar/csrc/`) | Dual-shape SM12x gated SiLU NVFP4 MoE (`qf_moe` T=1..8 + `qf_moe_tc` T=9..64, auto-fallback on TP>1/SM90/SM100) | **ON** (`QUASAR_MOE=1`) |
| `0002-quasar-prefill-hc-mix-fp8-tc.patch` | Quasar native (`hc_mix_prefill.py`) | Prefill fused RMSNorm + FP8-TC `hc_mix` for `hs=2560` & `hs=2048` | **ON** (`QUASAR_PREFILL_HC_FP8=1`) |
| `0003-quasar-mid-reasoning-eos-guard.patch` | Quasar native (`#168`) | Mid-reasoning EOS stop-sequence guard in `req.py` | **ON** (`QUASAR_REASONING_EOS_GUARD=1`) |
| `0004-quasar-qsa-nvfp4-kv.patch` | Quasar native (`nvfp4_kv.py`) | Storage-only `QSANVFP4KVCacheMethod` (zero `dq_k/dq_v` dead workspace) + vectorized PDL KV extraction | **ON** (`QUASAR_QSA_NVFP4_KV=1`) |
| `0005-quasar-sm120-online-fp8-wide-verify.patch` | Quasar native (`sm120_online_fp8.py`, `wide_gemm.py`, `mc_topk`) | Online rowwise-FP8 dense linears/HC/`lm_head`, W8A16 wide-verify (`M≤128`), multi-CTA `mc_topk`, SM120 FP8 QSA indexer prewarm | **ON** (`QUASAR_ONLINE_FP8=1`, `QUASAR_MC_TOPK=1`) |
| `0006-quasar-qwen4-35b-a3b-support.patch` | Upstream `#55220` + Quasar fix | Native `Qwen4-35B-A3B` 1M context support + `enable_thinking=False` precedence fix | **ON** |
| `0007-quasar-dflash2-frspec.patch` | Quasar native | Dual-model DFlash2 hidden-state capture, 96K FP8 FR-Spec candidate scoring, YaRN draft config fix | **ON** (`--spec-algo dflash`) |
| `0008-quasar-qsa-ring-size.patch` | Quasar native | Dynamic QSA pending index-key ring supporting `DFlash2 block_size=8` | **ON** |
| `0009-quasar-sm120-inplace-qsa-decode.patch` | Quasar native (`qsa_fp4_sparse_decode.py`) | In-place NVFP4 QSA sparse decode straight from KV pool (zero scratch, PDL, empty-split skip) | **ON** (`QUASAR_QSA_INPLACE_FP4_DECODE=1`) |
| `0010-quasar-gdn-prefill-ple-fix.patch` | Upstream `#54948` + `#55079` | PLE prefetch abort cleanup (ON) + split-plane GDN prefill fusion (opt-in default `0` after SM120 A/B) | PLE fix **ON** / GDN fusion `0` |
| `0011-quasar-gdn-verify-wave.patch` | Upstream `#55370` + `#55489` + Quasar `fb_view` fix | SM120 GDN verify `BV=8` tiling, CUDA verify conv, ReplaySSM active-row commit, one-pass PLE verify conv | **ON** |
| `0012-quasar-dflash-aux-graph-grammar-flush.patch` | Upstream `#55462` + `#55540` | DFlash2 startup pre-captured aux draft-KV graphs (9 decode buckets) + grammar stream flush | **ON** (`SGLANG_OPT_DFLASH_AUX_GRAPH=1`) |
| `0013-quasar-fp8-hc-boundary-fusion.patch` | Quasar native (`hc_mix2_triton.py`, `hc_mix_wide.py`) | Rowwise-FP8 HC layer-boundary fusion (K0 registers, `cos=1.000000`, `1.17×–1.21×` faster) + DFlash capture guard | **ON** (`QUASAR_HC_BOUNDARY=1`) |
| `0014-quasar-sm120-sparse-prefill-router.patch` | Upstream `#55377` + `#55496` subset | SM120 CUDA sparse GQA prefill (`max_diff=0`, `1.51×–1.53×` faster) + small-M `tiny_gemm_bf16` MoE router | **ON** (`QUASAR_SM120_SPARSE_PREFILL=1`, `QUASAR_TINY_ROUTER=1`) |
| `0015-quasar-vram-reclaim-embed-offload-fi-workspace.patch` | Upstream `#48252` + `#48258` | `--ple-offload-token-embedding` (`+1.184 GiB` VRAM, bitwise identical) + release unused `384 MiB` FlashInfer workspace | **ON** (auto on `qwen38` & `32g`) |
| `0016-quasar-qsa-mtp-draft-extend-opts.patch` | Upstream `#55533` + Quasar NVFP4 fixes | Selected-row `DRAFT_EXTEND_V2` QSA/MTP + KV-only prefill split + 3D reshape fix for NVFP4 draft KV + in-place decode `rows` slice | **ON** |
| `0017-quasar-hicache-nvfp4-kv-host.patch` | Upstream `#55481` | `MHATokenToKVPoolFP4Host` L2 Host-RAM HiCache for token-scaled NVFP4 KV pools | Opt-in (`--hicache-size <GB>`) |
| `0018-quasar-fast-startup-warmup.patch` | Upstream `#55317` | 8-thread background local safetensors page-cache warmup (`checkpoint_warmup.py`), selective MTP shard filter, O(1) Qwen4 expert matcher, 4 MiB chunked Marlin FP4 scale permutation | **ON** (`SGLANG_DISABLE_CHECKPOINT_WARMUP=0`) |
| `0019-quasar-dflash-adaptive-verify.patch` | Upstream `#55442` | Opt-in training-free uniform adaptive DFlash2 verify widths (`D-cut`, TVD=0, multi-width CUDA graphs eliminating C8–C16 compute knee) | Opt-in (`--adaptive-verify-widths 4,6,8`) |
| `0020-quasar-dmtp-speculative.patch` | Upstream `#55468` + `3f85a4d3` scope/sampler fixes | DMTP (`Native MTP T1 + Dual-Anchor DFlash2`, `DMTPWorkerV2`) supporting `Piggy12/Qwen4-35B-A3B-dmtp` | Auto on DMTP draft checkpoints |
| `0021-quasar-hicache-jit-prewarm.patch` | Upstream `#55212` | Background HiCache TMA JIT kernel prewarm during weight loading (takes ~8–9 s JIT off critical path) | **ON** (`SGLANG_HICACHE_JIT_PREWARM=1`) |
| `0022-quasar-sm121-kda-fallback.patch` | Upstream `#55679` | SM121 (DGX Spark / GB10) QSA KDA varlen fallback for Qwen4 8:1 GQA shapes | **ON** (automatic on SM121) |
| `0023-quasar-sm120-b12x-nvfp4-moe.patch` | Upstream `#55522` | Opt-in FlashInfer B12x NVFP4 W4A4 prefill MoE on SM120 (`+30.1%` 386K prefill → `29,114 tok/s` on RTX PRO 6000) | Opt-in (`--b12x-moe-min-tokens 256`) |
| `0024-quasar-mxfp8-ple-compressed-tensors.patch` | Upstream `#47882` | `Qwen4ExpMxfp8Embedding` (FP8 E4M3 + group-32 E8M0 scales) for `compressed-tensors` Qwen4 checkpoints | **ON** (auto on compressed-tensors) |
