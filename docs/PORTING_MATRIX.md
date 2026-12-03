# Quasar Upstream Porting Matrix (Pennyroyal 3.1.7 → SGLang `79bc8ce8`)

Base pinned upstream SGLang commit: `79bc8ce8d4df09234c9c0d7cb63bb9f459205c2b` (2026-12-03 `main`, `torch==2.14.1`, `flashinfer_python[cu13]==0.7.5.post1`, `tilelang==0.1.12`).

| Capability | Status in Upstream `79bc8ce8` | Quasar Status | Notes |
|---|---|---|---|
| **SGLang `#50306` GDN 0-sync + 4-variant prewarm** | Native upstream | **Inherited (0 lines)** | Plus FlashInfer `0.7.5.post1` `#9357` disk cache |
| **SGLang `#43032` Packed varlen PLE short conv** | Native upstream (`qwen4_short_conv.py`) | **Inherited (0 lines)** | Zero >2.2 GiB mixed-prefill OOM |
| **SGLang `#50622` / `#53163` QSA sync & FA2 scratch** | Native upstream | **Inherited (0 lines)** | `qwen_sparse_attn_backend.py` |
| **SGLang `#54463` `causal_conv1d_triton` prefetch ring** | Native upstream | **Inherited (0 lines)** | 100% bit-exact |
| **SGLang `#50449` / `#176` `qwen3_coder` JSON guard** | Native upstream | **Inherited (0 lines)** | Brace arrays & NaN/Inf safe |
| **Multi-agent Prefill Share (`#41273` successor)** | Native upstream (`shortest_prefill_chunk_limit`) | **Inherited (0 lines)** | Built into `SchedulePolicy` |
| **SM120 Gated FP4 Tensor-Core MoE (`qf_moe` + `qf_moe_tc`)** | Missing (upstream only handles ReLU² non-gated) | **Ported (`patches/sglang/0001` + `quasar/csrc/`)** | `git apply --check` PASS (37 lines) |
| **Prefill `hc_mix` Fused RMSNorm + FP8-TC** | Missing (`hc_mix_splitk` only covers `M ≤ 24`) | **Ported (`patches/sglang/0002` + `quasar/kernels/hc_mix_prefill.py`)** | `git apply --check` PASS (46 lines) |
| **Mid-reasoning EOS guard (`#168`)** | Missing (`req.py:_check_token_based_finish`) | **Ported (`patches/sglang/0003`)** | `git apply --check` PASS (40 lines) |
| **QSA NVFP4 KV Cache (41% VRAM savings)** | Missing (`qwen_sparse_attn_backend.py` FP8/BF16 only) | **Ported (`patches/sglang/0004` + `quasar/kernels/nvfp4_kv.py`)** | `git apply --check` PASS (309 lines; includes exact storage-only `QSANVFP4KVCacheMethod` capacity planner!) |
| **SM120 Online FP8 Dense + W8A16 Wide-Verify (1–64 rows) + `mc_topk`** | Missing (`qwen4_exp.py` BF16 dense, `qsa_indexer.py` 4-CTA) | **Ported (`patches/sglang/0005` + `quasar/kernels/{sm120_online_fp8,w8a16_gemv,wide_gemm,mc_topk}.py`)** | `git apply --check` PASS (133 lines; fits 71 GiB model + 1.58M KV in 96 GB) |
| **FR-Spec 96K Block Verify + 4-Row Grouped QSA MQA + 6-in-1 GDN** | Partial (`block_verify` & `hot_token_id` upstream) | **Kernels ready (`quasar/kernels/{block_verify,fused_draft_sample,gdn_prep}.py`), Phase 2 benchmark** | Benchmark upstream `79bc8ce8` first; only port paths that beat upstream |
