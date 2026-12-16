# Changelog

All notable releases of **Quasar** are documented in this file.

---

## [v0.28.0] - 2026-12-16

### Highlights
- **New Long-Context Prefill Records on Both Flagship Models**: On a single `RTX PRO 6000 Blackwell (96 GB · 350 W)`, **`Qwen4-35B-A3B-NVFP4`** crosses **30K tok/s** on `128K` diverse needle prefill for the first time (**`30,597.3 tok/s`**, `4.18 s` TTFT, `16K` Agent `C8 T1` Cold TTFT down to **`694.9 ms`**), while **`Qwen3.8 Flash-Next (85B-A10B)`** jumps **`+625–+677 tok/s`** to **`16,502.7 tok/s` (`7.76 s`, `1.50 ms` TPOT)** at `128K` and **`16,260.3 tok/s` (`11.36 s`)** at `184K` (`C8 T2` **`728.6 tok/s`**, `C16 T=0.7 ITL p95` **`28.79 ms`**).
- **Zero-`normed` Per-Branch-FP8 Prefill HyperConnection**: Rewrote prefill HyperConnection boundary fusion to eliminate the `80 MiB` BF16 `normed` intermediate (`-82.3 MiB / -57.2%` workspace VRAM), fuse down-projection + blockwise FP8 quantization, and reconstruct exact FP32 norm from L2-resident activations (**tighter accuracy `cos = 0.999998`**, **`1.22×–1.58×`** Cold-L2 speedup, generalized to `H <= 4096`).
- **Hybrid Union-Only `FP8-PV` & Fused Output Gate in SM120 QSA Sparse Prefill**: Enabled `FP8-PV` exclusively on high-overlap union tiles (keeping exact `BF16-PV` on scattered wide rescue tiles) and fused `output * sigmoid(gate) * v_scale` directly into the output epilogue (`128/128` multi-geometry parity PASS, **`1.28×–1.37×`** faster on `Qwen3.8` / **`1.13×–1.18×`** on `Qwen4-35B`).
- **Native FP8 E4M3 DFlash2 `2K`-Ring Draft KV & 1-Launch Strided NVFP4 KV Store**: Added native FP8 E4M3 direct-write context KV and SM120 XQA draft attention (default on SM120 sliding-window rings, overrideable via `--draft-kv-cache-dtype bf16`: **`1.29×–1.37×`** faster 5-layer draft attention, **50% smaller draft KV ring**, lifting `Qwen3.8` ready free VRAM by **`+660 MiB`** to **`2,359 MiB`** / `3.11 GB` PyTorch headroom!), plus a 1-launch strided SM120 NVFP4 KV quantize+scatter kernel (**`4.12×–4.91×`** in-graph, `54/54` bit-exact `torch.equal`).
- **GDN Prefill Skip, SM120 Extend-Attention, HiCache Mamba Async Copy & Qwen4 OpenAI APIs**: Skipped wasted padded tail chunks in GDN prefill graphs (**`1.09×–6.15×`**, bit-exact), tuned SM120 Triton extend-attention tiles & 3-stage pipelines (**`1.68×–2.44×`** at `head_dim=128`), upgraded Mamba/PLE side-state HiCache transfers to stream-ordered GPU copies + parallel in-flight load-back, fixed Mamba stale COW rematch state clearing, and unified Qwen4 OpenAI thinking/control-token/tool-call error handling.

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE, `0` errors) | `v0.27.0` | **`v0.28.0`** |
|---|---|---:|---:|
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `128K` Diverse Needle HIT (`TTFT`) | `29,867 tok/s` (`4.30 s`) | **`30,597 tok/s`** (**`4.18 s`**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T1` / `C8 T1` Cold TTFT | `622.8` / `710.2 ms` | **`609.8` / `694.9 ms`** |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C16 T=0.0` `ITL p95` / Ready Free VRAM | `15.5 ms` / `19,155 MiB` | **`13.41 ms`** / **`19,295 MiB`** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `128K` Diverse Needle HIT (`TTFT` / `TPOT`) | `15,878 tok/s` (`8.07 s`) | **`16,503 tok/s`** (**`7.76 s` / `1.50 ms`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `184K` Diverse Needle HIT (`TTFT`) | `15,584 tok/s` (`11.85 s`) | **`16,260 tok/s`** (**`11.36 s`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C4 T1` / `C8 T1` Cold TTFT | `1,446.5` / `1,609.4 ms` | **`1,361.1` / `1,578.0 ms`** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C8 T2` / `C16 T=0.7 ITL p95` | `653.8` / `28.99 ms` | **`728.6 tok/s`** / **`28.79 ms`** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | Ready Free VRAM / `eval-kl` (`v0.27`→`v0.28`) | `1,699 MiB` (`2.47 GB`) | **`2,359 MiB` (`3.11 GB`, `+660 MiB`)** / **`95.3%` PASS** |

### New Features & Improvements
- **Blackwell SM12x Kernels**:
  - Zero-`normed` per-branch-FP8 prefill HyperConnection (`-82.3 MiB` workspace, `cos = 0.999998`, `1.22×–1.58×`).
  - Hybrid union-only `FP8-PV` + fused sigmoid output gate + `v_scale` epilogue in SM120 QSA sparse prefill (`QUASAR_SM120_SPARSE_PREFILL_FP8_PV=0` opt-out).
  - Single-launch strided SM120 NVFP4 KV quantize+scatter (`4.12×–4.91×` in-graph, `2.85×` prefill, bit-exact `torch.equal`).
  - Padded-chunk early return in GDN prefill kernels (`1.09×–6.15×`) and SM86/SM89/SM120 3-stage Triton extend-attention tuning (`1.68×–2.44×` at `head_dim=128`).
- **Speculative Decoding**:
  - Native FP8 E4M3 DFlash2 `2K`-ring draft KV (single-launch direct-write FP8 + SM120 XQA attention, `1.29×–1.37×` faster, 50% smaller draft KV pool, auto-enabled on SM120 sliding-window rings).
  - Non-power-of-2 group-count padding (`G_PAD`) unlocking fused DFlash2 grouped-conv + RMSNorm on `Qwen3.8` (`G=160`, `1.31×–1.35×`) and future `H=3072` (`G=192`, `1.33×–1.40×`).
- **HiCache, Startup & OpenAI / Multimodal API**:
  - Stream-ordered GPU kernel copies for Mamba/PLE side-state HiCache transfers and parallel sub-agent Mamba load-back beside an in-flight host-only anchor.
  - Hardened background OS page-cache checkpoint prefetching (`SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH`, auto-enabled on discrete GPUs and auto-skipped on UMA/GB10, `drop_cache`, and `encoder_only` modes).
  - Unified Qwen4 `enable_thinking` / `reasoning_effort` (including `"off"`) / Anthropic `thinking` resolution with HTTP 400 on contradictions, control-token text preservation (including `Qwen4VLProcessor`), inline `<think>` shielding during tool parsing, and typed `ToolCallParseError` responses respecting caller `stop_token_ids`.

### Bug Fixes
- **Mamba Stale COW Rematch Clearing**: Fixed a RadixCache edge case where an unadmitted request holding a Mamba state slot across a rematch whose COW source was evicted could prefill on stale state instead of clearing the slot.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.28.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.27.0] - 2026-12-15

### Highlights
- **DFlash2 NVFP4 Marlin Draft `lm_head`**: Added `--speculative-dflash-lm-head-dtype {fp8,nvfp4}` supporting both full-vocabulary (`248K`) DFlash2 and split `96K` NVFP4 Marlin + `1K` FP8 Dynamic FR-Spec Ring while keeping target verification exact (`3.02×–3.26×` faster vs BF16, `1.50×–1.79×` faster vs FP8). Lifts `Qwen4-35B-A3B` single-stream `C1` to **`687.4 tok/s`** 3-prompt avg (`struct_json` **`1,034.0 tok/s`**), `128K` prefill to **`29,867.2 tok/s` (`4.30 s`)**, and 16K Multi-Agent to **`C4 T3 1,045.2 tok/s`** (`2.72 ms` TPOT) and **`C8 T3 1,551.2 tok/s`** (`6.28×` prefix reuse).
- **Generalized SM120 In-Place FP4-Pool QSA Sparse Prefill**: Generalized SM120 FP4-pool tile-union QSA sparse prefill from hardcoded `16×2` (`GRP=8`) to arbitrary `(HQ, HKV)` geometries with a native single-pass 6-warp `GRP=12` CTA for **`Qwen3.8 Flash-Next` (`24×2`)** and a rewritten SM120 FP16 Tensor-Core (`mma.sync.m16n8k16` + `cp.async`) scattered-row kernel (`2.17×–2.75×` on high-overlap union, `4.05×–4.40×` vs scalar and `1.21×–1.69×` vs `dequant + Triton` on scattered rows, `11/11` parity `cos = 0.999973–1.000000`). Pushes `Qwen3.8 Flash-Next` to **`128K 15,877.5 tok/s` (`8.07 s`)**, **`C16 T=0.0 1,241.0 tok/s`** with all-time lowest **`28.93 ms` `ITL p95`**, and **`eval-kl 96.6%–97.7%` Top-1**.
- **Single-Launch Triton Draft Sampling Param Resolver**: Replaced 6–8 per-step CUDA graph host/device ops across DFlash2, DMTP, DSpark, Domino, and LiLiCorr with a single bit-exact Triton kernel (`2.17×–2.83×` faster, `13.3–17.4 µs → 6.1 µs`).
- **Zero-Temp-Alloc PLE Prefill & API Hardening**: Eliminated `200–256 MiB` of temporary PLE prefill padding allocations (`+98 MiB` net free VRAM on `Qwen3.8`), added mint-only `HealthCheckRids` (rejects spoofed `HEALTH_CHECK_*` IDs with HTTP `400`), and enforced `--trust-request-chat-template` uniformly across `/v1/responses`.
- **RTX PRO 6000D (84 GB) First-Class Support & Fixes (#3)**: Fixed the SM120 QSA PTX verify `int64` index-tensor crash during CUDA graph warmup / FlashInfer autotune, fixed `--profile auto` misclassifying PLE-equipped `Qwen4-35B-A3B` checkpoints as `qwen4-flash-next`, and unlocked the full **`8,000,000` NVFP4 KV pool** on `qwen4-35b-8m` for 84 GB RTX PRO 6000D (`~76.3 GiB` total, `~7.3–9.1 GiB` headroom).

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE) | `v0.26.0` | **`v0.27.0`** |
|---|---|---:|---:|
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | Deterministic `C1` 3-Prompt Avg (`struct_json`) | `653.1` (`960.6`) | **`687.4 tok/s`** (**`1,034.0`**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | 16K Multi-Agent `C4 T3` Patch (`TPOT`) | `964.5 tok/s` (`2.96 ms`) | **`1,045.2 tok/s`** (**`2.72 ms`**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | 16K Multi-Agent `C8 T3` Patch (`TTFT`) | `1,409.7 tok/s` (`145.5 ms`) | **`1,551.2 tok/s`** (**`117.8 ms`**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `128K` Diverse Needle HIT (`TTFT`) | `29,433 tok/s` (`4.35 s`) | **`29,867 tok/s`** (**`4.30 s`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C16 T=0.0` Burst (`ITL p95`) | `1,216.4 tok/s` (`29.09 ms`) | **`1,241.0 tok/s`** (**`28.93 ms`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `128K` Diverse Needle HIT (`TTFT`) | `15,788 tok/s` (`8.10 s`) | **`15,878 tok/s`** (**`8.07 s`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | Ready Free VRAM / `eval-kl` Top-1 | `1,601 MiB` / `95.8%` | **`1,699 MiB`** / **`96.6%–97.7%`** |

### New Features & Improvements
- **Speculative Decoding**:
  - `--speculative-dflash-lm-head-dtype {fp8,nvfp4}` for SM120 NVFP4 Marlin draft `lm_head` across full-vocab and split `96K` NVFP4 + `1K` FP8 Dynamic FR-Spec Ring.
  - Single-launch Triton draft sampling parameter resolver (`resolve_draft_params_by_slot_triton`) across DFlash2, DMTP, DSpark, Domino, and LiLiCorr.
- **Blackwell SM12x Kernels**:
  - Arbitrary `(HQ, HKV)` SM120 in-place FP4-pool QSA sparse prefill with native 6-warp `GRP=12` CTA (unlocks `Qwen3.8 Flash-Next`, `TP > 1`, and future `Qwen4 Flash-Next`) and Tensor-Core `mma.sync.m16n8k16` + `cp.async` scattered-row kernel.
- **Memory, Hardware Sizing & API Security**:
  - Zero-temporary-allocation PLE prefill path (`+98 MiB` free VRAM on `Qwen3.8`).
  - Full `8,000,000` KV pool enabled on `qwen4-35b-8m` for **RTX PRO 6000D (84 GB)** (`eff_vram >= 82 GiB`), with clear VRAM warning on `qwen4-35b-12m`.
  - Mint-only `HealthCheckRids` and uniform `--trust-request-chat-template` enforcement across `/v1/responses`.

### Bug Fixes
- **SM120 QSA PTX Verify `int64` Crash (#3)**: Coerced `int64` index tensors (`req_pool_indices` from FlashInfer autotune / eager dummy forward batches) to `int32` in both `quasar/kernels/qsa_fp4_sparse_decode.py` and `quasar/csrc/qsa_sm120_fp4_verify.cu` with zero overhead on steady-state `int32` CUDA graphs. Thanks to `@ditupao` for the detailed root-cause report!
- **Auto Profile Detection on `Qwen4-35B-A3B` (#3)**: Fixed `detect_model_family()` so PLE-equipped `Qwen4-35B-A3B` checkpoints (`H=2048, L=40, E=256, I=512`) resolve to `qwen4-35b-1m` instead of `qwen4-flash-next`.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.27.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.26.0] - 2026-12-15

### Highlights
- **6/6 Multi-Agent Sweep & `+36%–+37%` High-Concurrency Lead**: In same-GPU head-to-head testing (`1× RTX PRO 6000 96 GB · 350 W`, `Qwen4-35B-A3B-NVFP4`), Quasar `v0.26.0` sweeps all 6 turns of the 16K shared-prefix Coding Agent benchmark (`C4` & `C8`) on both TTFT and throughput (`C8 T2` reaching **`1,500.7 tok/s`**, `+59.7%` faster with `3.02×` lower TTFT than Basalt `main`) and leads `C16` burst at both `T=0.0` (**`2,618.7 tok/s`**, `+37.0%`) and `T=0.7` (**`2,523.2 tok/s`**, `+36.1%`, **`13.13 ms` `ITL p95`**).
- **Single-Call CUDA Top-P Speculative Verification**: Fused tie-preserving FP32 softmax + FlashInfer AIR top-p renormalization into a single CUDA launch for DFlash2, DMTP, and DSpark (`T > 0, top_p < 1.0`), delivering **bit-exact (`cos = 1.0000000`)** **`1.47×–3.32×`** faster verification across `vocab = 248,320` (`C16 T=0.7 top_p=0.95` reaching **`2,853.9 tok/s`**).
- **Prefill HyperConnection 3→1 Boundary Fusion**: Fused `hc_combine + inject + gemma_rmsnorm + fp8_quant` into a single Triton kernel for prefill (`M >= 256`), cutting prefill boundary latency by **`1.40×` on `Qwen3.8 Flash-Next`** (`-8.65 ms` per 96 layers) and **`1.36×` on `Qwen4-35B`** (`-6.09 ms` per 96 layers).
- **New `Qwen3.8 Flash-Next` (85B-A10B) Records**: All-time highs on `128K` prefill (**`15,787.9 tok/s`**, `8.10 s`), `184K` prefill (**`15,619.5 tok/s`**, `11.82 s`), 16K Multi-Agent `C8 T3` (**`728.4 tok/s`** — first `>700` on 85B, `C8 T1` TTFT `-100.7 ms`), and `C16 T=0.0` (`1,216.4 tok/s`, all-time lowest **`29.09 ms` `ITL p95`**).
- **Codex CLI `/v1/responses` & Non-Blocking Video Preprocessing**: Added native Codex CLI `"type": "namespace"` tool flattening with inline `developer` instructions that preserve RadixCache prefix hits across multi-turn sub-agent calls, and offloaded Qwen-VL video frame preprocessing onto a dedicated worker thread off the async event loop.

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Workload (`Qwen4-35B-A3B-NVFP4`, True SSE) | Upstream SGLang `main` (`2026-12-14`) | Basalt `main` (`fc94700`, best KV) | **Quasar `v0.26.0`** |
|---|---:|---:|---:|
| **GPU KV Pool / Ready Free VRAM** | `3.78M` (`fp8`) / `3.7 GB` | `7.92M–13.27M` elastic (RAM PLE) | **`8.00M` (`nvfp4`) / `19.5 GB`** |
| **16K Agent `C4 T3` Patch** (`TTFT` / `Agg`) | `740 ms` / `346.7 tok/s` | `140 ms` / `931.7 tok/s` | **`112 ms` / `964.5 tok/s`** |
| **16K Agent `C8 T2` Tool** (`TTFT` / `Agg`) | `196 ms` / `922.7 tok/s` | `514 ms` / `939.6 tok/s` | **`170 ms` / `1,500.7 tok/s`** |
| **16K Agent `C8 T3` Patch** (`TTFT` / `Agg`) | `561 ms` / `647.4 tok/s` | `281 ms` / `1,193.1 tok/s` | **`146 ms` / `1,409.7 tok/s`** |
| **`C16 T=0.0` Burst** (`Agg` / `TTFT` / `TPOT`) | `1,479.7` (`295 / 9.37 ms`) | `1,911.7` (`473 / 5.95 ms`) | **`2,618.7` (`139 / 5.29 ms`)** |
| **`C16 T=0.7` Burst** (`Agg` / `TTFT` / `ITL95`) | `1,585.5` (`92 / 20.4 ms`) | `1,854.0` (`489 / 14.7 ms`) | **`2,523.2` (`132 / 13.1 ms`)** |
| **128K Diverse Needle** (`Prefill` / `TTFT`) | `8,235 tok/s` (`15.55 s`) | **`32,425 tok/s`** (`3.95 s`, `nvfp4`) | `29,433 tok/s` (`4.35 s`) |

### New Features & Improvements
- **Speculative Decoding**:
  - Single-call CUDA JIT top-p verification kernel with graph-pool ephemeral workspace safety and startup prewarm.
- **Blackwell SM12x Kernels**:
  - Deferred prefill HyperConnection boundary fusion (`M >= 256`) with `int64`-safe indexing for ultra-long sequences.
  - Tuned SM120 `shared_dn` GEMM tile schedules (`1.25×` kernel speedup on `Qwen3.8` and `Qwen4-35B`).
- **OpenAI / Responses & Multimodal API**:
  - Codex CLI `/v1/responses` namespace tool flattening and inline instruction labeling for prefix-cache preservation.
  - Dedicated background executor for Qwen-VL video decoding and resizing so concurrent text serving stays jitter-free.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.26.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.25.0] - 2026-12-14

### Highlights
- **Full-Chain Qwen4 / Qwen3.8 PLE Triton Fusion**: Fused 4-kernel PLE `norm-gate-norm` (`6.10×–8.26×` kernel speedup, `cos = 1.000000`, dynamic `H <= 8192`) and decode / varlen-prefill / target-verify `short-conv` (`1.35×–2.67×`, bit-exact) across all 40–48 layers.
- **SM120/SM121 QSA 4-Row Grouped Verify MQA**: Enabled 4-row grouped `[16, 128]` MMA verify scoring across both NEXTN (`W=4`) and DFlash2 (`B=4/8/12/16`), delivering **`2.33×–5.15×`** faster sparse verify scoring at 128K context (`max_err = 0.00000`).
- **VRAM Efficiency & MTP Draft Acceleration**: Shared target `embed_tokens` / `lm_head` onto draft workers before KV pool sizing (reclaiming **`+1.60 GB`** VRAM), added private SM120 NVFP4 Marlin draft `lm_head` for NEXTN/MTP (**`3.56×`** smaller, **`3.08×–3.38×`** faster vs BF16), and added EAGLE post-verify graph key bounds & pool presizing.
- **HiCache & Multimodal Reliability**: Added non-blocking HiCache Mamba slot parking, `mlock` kernel refusal circuit-breaking, and native `Qwen4VLProcessor` parallel tool-result media order alignment.

### Verification Highlights
- **`Qwen3.8 Flash-Next`**: `eval-kl` **`97.66%` Top-1 (`375/384`)**, `+322 MiB` extra free VRAM, `C1 +15.2%`, `C2 418.4 tok/s` (`+27.2%`), `C16 T=0.0 1,201.7 tok/s`.
- **`Qwen4-35B-A3B`**: 16K Multi-Agent `C4 T2 986.3 tok/s` (`TPOT 2.93 ms`), `C8 T2 1,407.9 tok/s` (`TPOT 3.95 ms`), `C8 T3 1,496.9 tok/s`, `128K HIT 29,337.0 tok/s`.

---

## [v0.24.0] - 2026-12-14

### Highlights
- **Mixed-Chunk Prefill + Decode Unlock on QSA**: Implemented straddled ratio-4 QSA extend compression, enabling `--enable-mixed-chunk` safely alongside DFlash2 (`-17%` to `-39%` active-decode ITL under concurrent prefill).
- **DFlash2 Direct-Write Context KV & Adaptive Survival Pruning**: Eliminated intermediate context KV staging buffers (`1.12×–1.22×`, `torch.equal`) and added cumulative-survival verify width pruning (auto `0.25`, lossless target output).
- **Mamba Branch-Tail Checkpoints, Async HiCache & Host `mlock`**: Preserved both branch-point and prompt-tail Mamba checkpoints (`99.0%` post-fork Turn-2 reuse), moved HiCache write-through backups off the request-finish path, and added graceful `--host-mlock`.
- **Single-Pass SM120 FP8TC & Native Prefill `flat_kv`**: Upgraded `wide_gemm` to single-pass register-resident FP8 quantization + zero-copy `_scaled_mm(out=out)` and native FP8TC prefill (`1.76×–3.29×`), lifting `Qwen3.8` `C8 T=0.0` to `937.8 tok/s` (`+18%`) and `Qwen4-35B` `C16 T=0.7` to `2,400.2 tok/s` (`13.73 ms` `ITL p95`).

---

## [v0.20.0 – v0.23.0] - 2026-12-10 – 2026-12-13

- **`v0.23.0`**: Staggered GDN ReplaySSM flushes (`4×` lower peak flush burst), full-layer DFlash2 online rowwise-FP8 `qkv_proj`/`flat_kv`, single-pass lossless GDN tuple commit, SM120 GDN circular verify V-tile tuning, startup QSA prefill JIT prewarm (`2.53×` faster cold 128K), and `--mixed-effort` agent benchmarking.
- **`v0.22.0`**: GDN ReplaySSM lazy-fold (`5×` fewer flushes), fused shared-expert gate-add epilogue in both `qf_moe_tc` and DP4A `qf_moe`, online `T_step` EMA calibration, `--adaptive-verify-bs-caps`, and `--reasoning-effort-kv-budget` (`Qwen4-35B` `C1 600.4 tok/s`).
- **`v0.21.0`**: Closed the `M=65..255` SM120 HyperConnection dead zone (`4.0×–4.36×`), added GDN `in_proj_ba` BF16 split-K GEMV (`2.50×`), adaptive-width early aux commit, `--session-pin-ttl` Radix/Mamba pinning, `--unique-prompt` zero-prefix benchmarking, and Day-0 SM12x model matrix / `quasar regress`.
- **`v0.20.0`**: AOT SM120 PTX NVFP4 Tensor-Core QSA verify attention + fused output gate, overlapped DFlash2 auxiliary hidden-state commit, and tail-window prefill tapping.
