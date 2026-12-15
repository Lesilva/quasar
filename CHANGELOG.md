# Changelog

All notable releases of **Quasar** are documented in this file.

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
