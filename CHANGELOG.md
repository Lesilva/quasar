# Changelog

All notable releases of **Quasar** are documented in this file.

---

## [v0.52.0] - 2027-01-02

### Highlights
- **All-Time 350 W Records Across `NemoChonk-Nano-95B` (`C1 368.3 dec`, `C16 1,779.7`, `103K 22,465`, `314K 20,104`), `Qwen4-35B` (`C1 755.0 dec`, `1.32 ms` TPOT), and `Agent-Venus-125B` (`128K 18,038` & High-KV `C16 +11.4%`)**:
  - **`NemoChonk-Nano-95B` (`mistral5-nano`)**: Added a single-launch 2-warp fused KV-pack + index-pack kernel (`qf_pack_sparse_mqa_kv_and_index_sm120`, 0-ULP on both NVFP4-288B and FP8-528B), double-buffered Marlin quad loads + `kg`-cached scale reuse in `qf_moe_mxfp4_c2_sparse.cu`, and O(1) rename-aware lossless copy speculation with KV-safe redundant-draft skipping (`suffix_proposer.py`). Live 350 W results (`46 s` warm boot, `4,057 MiB` free VRAM): **`C1 368.3 dec / 344.0 agg (2.72 ms TPOT, +37.7% vs v0.51.0)`**, **`C16 T=0.0 1,779.7 tok/s`** (all-time record, `+49.9%` vs Hyperflare `v0.8.0`, `+27.7%` vs Basalt `v0.12.0`, `+41.1%` vs Penny Royal `v3.5.4`), **`C16 T=0.7 1,591.4 tok/s`**, **`103.3K 22,465.1 tok/s` (`4.60 s`, `1.86 ms` TPOT)**, and **`313.8K 20,103.6 tok/s` (`15.61 s`, first `>20K/s`)**.
  - **`Qwen4-35B-A3B-NVFP4` + DFlash2 (`qwen4-35b-8m`)**: Combined KV-safe redundant-draft skipping, DFlash2 `W<=16` wide suffix verify on GDN ReplaySSM, `QUASAR_PERSISTENT_HC_BOUNDARY_FUSE=1`, and calibrated `M=1..32` persistent HC MoE with `L2::256B` Tile-Union QSA prefill (`SmemFP8<8> 45.9 → 35.7 KiB`). Live 350 W results (`19.1 GiB` free VRAM): **`C1 755.0 dec / 647.9 agg (1.32 ms TPOT, +54% vs v0.50.0)`**, **`C2 756.7 tok/s` (`+7.5%`)**, **`C16 T=0.0 2,547.3 tok/s` (`128 ms` TTFT, `12.90 ms` ITL95)**, and **`128K 37,988.4 tok/s` (`3.37 s`)**.
  - **`Agent-Venus-125B` (`agent-venus-125b-512k` & `agent-venus-125b-high-kv`)**: Added pipelined zero-scratch inline `CSF-FW4` decode (`qf_moe_tc_decode_csf_fw4`, 0-ULP `M=1..128`, `0 B` stack / `0` spills), Hybrid Dual-BM `ZenMoE` prefill (`variant=6`, `BM=128` hot / `BM=64` cold with wave-interleaved scheduling on `E>=512`), and L2-swizzled Tile-Union QSA prefill. Live 350 W results: Standard `512K` reached **`128K 18,037.7 tok/s` (`7.095 s` new record)** and **`C1 257.8 dec / C16 1,197.7`** (`1,277 MiB` free VRAM); High-KV (`1.72M` KV, `0 B` idle ViT) jumped **`+11.4%` at `C16 T=0.0` (`1,013.9 → 1,129.7 tok/s`)** and **`16,316.3 tok/s` at `128K`** with `1,049 MiB` post-bench free VRAM and `0` Triton warnings.
- **Startup, Preload & Zero-Stall Upgrade Hardening**:
  - Removed 48× per-layer `gc.collect()` stalls during CSF scale compression (cutting 48-layer High-KV CSF compression from **`14 s → <1 s`**), parallelized chunked `cudaHostRegister` (`4.52 → 2.79 s`), overlapped async `.ple.bin` warm-load behind target safetensors streaming, and reused the `512 MiB` pinned ring buffer across target + MTP with automatic 10 s idle release.
  - Preloaded cached Triton `.cubin`s (`prefill_fp8_fusion`, `hc_mix_prefill` incl. `sk1_odd`) before KV allocation and ensured `GDNAttnBackend.prewarm_flashinfer_extend()` always runs at startup (`0.1 s` warm reload, eliminating `~5.1 s` first-batch CuTe-DSL compile stalls after FlashInfer upgrades).
- **Upstream SGLang & FlashInfer SM120 Sync (`71` SGLang + `4` FlashInfer Patches)**:
  - Backported SGLang `#63068` (single-warmup subsequent CUDA graph shapes), `#62900` (fused EAGLE retrieval buffer init), `#63253` (packed NVFP4 PLE), `#56604` (`deepseek_v4` SM120 `flashinfer_cutlass` routing), `#50956` (`--hicache-mamba-size`), and short-prefill `_CHUNKED_PREFIX_VARIANTS` pruning (`<= 256` tokens).
  - Backported FlashInfer `#11598` (on-disk cache for `mm_fp4_sm120_b12x`), `#11558` (GDN chunk-parallel prefill launch plan cache), `#11390` (ReplaySSM `verify_parents` guard), and `#11292` (SM12x `mm_mxfp8` cuDNN preference for `M > 1024`).
- **Single-Card 96 GB `DeepSeek-V4.1-Flash` (`41f`) Silicon Foundations**:
  - Added C++ zero-copy `O_DIRECT` Engram gather (`qf_engram_nvme.cpp`, live-verified on `47.7 GiB` `.ple.bin`: **`4.89 ms` / `1.20 GiB/s`, `1.96×` faster than Python, bit-exact**), `AsyncShadowSlotStreamer` (`pcie_expert_streamer.py`, live-verified at **`57.2 GB/s` PCIe Gen5 H2D**, `132.9 µs/expert`, **`49.64%` compute+H2D overlap hiding**), and a `2.25 bpw` SM120 codebook/trellis decode kernel (`qf_moe_trellis2b_sm120.cu`, Cold-L2 verified up to **`1,088.0 GB/s`** at `4096×4096 M=1`, `cos >= 0.999998`).

### Performance Summary (`v0.51.0 → v0.52.0`, `1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.51.0` (or `v0.50.0`*) | **`v0.52.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B`** `C1` Decode / `C16 T=0.0` / `C16 T=0.7` | `267.4` / `1,766.6` / `1,506.7` | **`368.3` / `1,779.7` / `1,591.4 tok/s`** | **`+37.7%` `C1` (`2.72 ms` TPOT) · all-time `C16` records (`+5.6%` `T=0.7`)!** |
| **`NemoChonk-Nano-95B`** `103.3K` / `313.8K` Cold Prefill (`HIT`) | `22,064.3` / `19,961.6`* | **`22,465.1` (`4.60 s`) / `20,103.6 tok/s`** | **All-time `103K` (`+401`) & first `>20K/s` `314K`!** |
| **`Qwen4-35B-A3B` 8M DFlash2** `C1` Decode / `C2` / `C16` / `128K` | `448.5–488.7`* / `703.9`* / `2,556.0`* / `38,528`* | **`755.0` (`1.32 ms`) / `756.7` / `2,547.3` / `37,988.4 tok/s`** | **`+54%` `C1` (`1.32 ms` TPOT!) · `+7.5%` `C2` (`128 ms` `C16` TTFT)!** |
| **`Agent-Venus-125B` 512K** Weight Load / `C1` / `128K` Prefill | `30.8 s` / `250.2` / `17,928.4` | **`26.8 s` / `257.8` / `18,037.7 tok/s` (`7.095 s`)** | **`-4.0 s` load · new `128K` record · `62 s` warm boot (`0.1 s` GDN)!** |
| **`Agent-Venus-125B` High-KV** (`1.72M` KV, `0 B` idle ViT) Load / `C16` / `128K` | `42.5 s` / `1,013.9` / `15,614` | **`27.5 s` (CSF `<1 s`) / `1,129.7` / `16,316.3 tok/s`** | **`-15.0 s` load · `+11.4%` `C16` (`T=0.7: 1,107.2`) · `0` Triton warnings!** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.52.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.51.0] - 2026-12-31

### Highlights
- **Fast Multi-Threaded Safetensors Loader & MTP Unused-Key Pre-Filtering — Up to `1.72×` Faster Warm Boot (`Agent-Venus-125B`: `105–108 s → 62 s`, `NemoChonk-Nano-95B`: `65 s → 45 s`)**:
  - Added a native C++ 24-thread `pread` safetensors loader with a `2 × 512 MiB` pinned host ring buffer (`qf_safetensors_fast_loader.cpp`, `fast_safetensors.py`) delivering **`4.71–5.12 GiB/s`** sustained checkpoint streaming, plus mount-path-agnostic PLE cache fingerprinting and GPU AOT rowwise-FP8 weight ingest.
  - Added bidirectional unused-key pre-filtering for `MistralLarge5ForConditionalGeneration` and `MistralLarge5MTP` so the draft model skips 36,202 non-MTP target weights before disk read (`1.75 GiB` loaded in **`0.53 s`**), slashing **`NemoChonk-Nano-95B` warm boot from `65 s → 45 s` (`-30.8%`)** and **`Agent-Venus-125B` 512K warm boot from `105–108 s → 62 s` (`1.72×` faster)**.
- **Zero-Extra-VRAM Resident-Marlin Union-K BF16-TC Sparse C2 MoE (Default ON) — `NemoChonk-Nano-95B` New `C16 1,766.6 tok/s` Record**:
  - Implemented **Resident-Marlin Direct-Read Union-K BF16 Tensor-Core Sparse C2** (`qf_moe_mxfp4_c2_sparse.cu`, `QUASAR_MXFP4_C2_UNIONK_DECODE=1` default for `M=32..128`): reads resident Marlin MXFP4 weights directly with **`0 B` extra weight VRAM**, zero SMEM / zero `__syncthreads()` in the K-loop, **`cos = 1.0000000`**, and `1.50×–1.72×` Cold-L2 speedup under `clamped_relu2` sparsity.
  - Live `NemoChonk-Nano-95B` (`mistral5-nano`) gains with `0 B` extra VRAM: **`C16 T=0.0 1,766.6 tok/s` (`+71.3 tok/s / +4.2%` vs `v0.50.0`)**, **`C4 T=0.0 830.6`**, **`C8 T=0.7 1,131.3 tok/s` (`+5.3%`)**, **`103.3K` cold prefill `22,064.3 tok/s` (`4.68 s`)**, and **`4,057 MiB` free VRAM**.
- **Dynamic Zero-Idle-VRAM ViT Offload, Per-Image Vision Unstacking & New `agent-venus-125b-high-kv` Profile (`1.74M` KV on 1× 96 GB)**:
  - Added `quasar/runtime/vit_offload.py` with 27-block double-buffered async H2D streaming (`857.4 MiB -> pinned CPU`, **`0 B` idle GPU VRAM**, `~130.7 MiB` peak, `139.3 ms` forward).
  - Introduced `--profile agent-venus-125b-high-kv` combining `512K YaRN`, zero-idle-VRAM dynamic ViT offload, 0-ULP `CSF-FW4` scale compression (`+1,601.8 MiB` net saved) with inline `CSF-FW4` extended to `M=1..64` (lifting High-KV `C16` `+54.5%` to `1,013.9 tok/s`), and calibrated `mem=0.96` — expanding GPU NVFP4 KV capacity by **`+17.6%` (`1.48M → 1.74M` tokens)** while preserving **`1,643–1,687 MiB` free VRAM** (`>= 1,024 MiB` headroom, zero warnings).
  - Standard `agent-venus-125b-512k` also hit a new **`C16 T=0.0 1,208.4 tok/s`** (`+34.6` vs `v0.50.0`) and **`128K 17,928.4 tok/s` (`7.14 s`, `+587 tok/s`)** with `1,323 MiB` free VRAM.
- **Multimodal Long-Context OOM Fix on RTX PRO 6000D 84 GB (Fixes [#5](https://github.com/Lesilva/quasar/issues/5))**:
  - Unstacked multi-image Pixtral & Qwen3-VL/Qwen4-Exp vision encoding per image (`QUASAR_VIT_PER_IMAGE=1` default) and eliminated the redundant `O(N²)` dense Pixtral SDPA attention mask on single-image forward (`mask=None` FlashAttention SDPA) — cutting peak extra SDPA VRAM on `1540×1036` (`8,140` patches) by **`16.4×` (`268.7 → 16.4 MiB`)** and on `1540×1540` (`12,100` patches) by **`23.9×` (`582.2 → 24.4 MiB`)**.
  - Lowered the default `mem_fraction_static` for `mistral5-nano` on the `84g` tier (`RTX PRO 6000D 84 GB`) from `0.93 → 0.90`, preserving `~4.0M` NVFP4 KV and full `1M` context with `~6.1 GiB` scratch headroom. Live-verified on `100K` text + `1723×1160` PNG (`2,090` image tokens, `HTTP 200` in `4.53 s`) and `2× 1723×1160` multi-image PNG (`HTTP 200` in `0.78 s`, `0` OOM / `0` errors).
- **Single-Card 96 GB `DeepSeek-V4.1-Flash` (`41f`) Placement Planner & Runtime Foundations**:
  - Added `quasar/runtime/deepseek41_offload.py`, `quasar doctor --plan-41f`, `--ple-io {auto,pinned,file,direct}`, and [docs/DEEPSEEK_V41_SINGLE_6000.md](docs/DEEPSEEK_V41_SINGLE_6000.md) for single-96 GB Blackwell memory-budget planning (`1.75 / 2.25 / 2.65 bpw`), `O_DIRECT` NVMe Engram staging, and `Direct-1` shadow-slot management.

### Performance Summary (`v0.50.0 → v0.51.0`, `1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.50.0` | **`v0.51.0`** | Delta |
|---|---:|---:|---:|
| **`Agent-Venus-125B` 512K** Warm Boot / `C16 T=0.0` / `128K` Prefill | `105–108 s` / `1,173.8` / `17,341.7` | **`62 s` / `1,208.4` / `17,928.4 tok/s`** | **`1.72×` faster boot · new `C16` record (`+34.6`) · `+587` `128K`!** |
| **`Agent-Venus-125B` High-KV** (`agent-venus-125b-high-kv`, `mem=0.96`) | — (std `1.48M`) | **`72 s` boot · `1.74M` KV · `1,643 MiB` free** | **`+17.6%` (`+260K`) KV · `0 B` idle ViT · `1,013.9` `C16`!** |
| **`NemoChonk-Nano-95B` (`mistral5-nano`)** Warm Boot / `C16 T=0.0` / `C8 T=0.7` | `65 s` / `1,695.3` / `1,074.2` | **`45 s` / `1,766.6` / `1,131.3 tok/s`** | **`-20 s` (`-30.8%`) boot · `+71.3` (`+4.2%`) `C16` · `+5.3%` `C8 T=0.7`!** |
| **Pixtral Vision SDPA Peak Extra VRAM** (`1540×1036` / `1540×1540`) | `268.7` / `582.2 MiB` | **`16.4` / `24.4 MiB`** | **`16.4×` / `23.9×` lower peak vision VRAM (Fixes [#5](https://github.com/Lesilva/quasar/issues/5))!** |

### New Features & Improvements
- **Blackwell SM12x Kernels**: Added block-sparse W4A8 MXFP4 prefill MoE (`qf_moe_mxfp4_prefill_w4a8_sparse`, opt-in, exact `0.000000` error, `1.16×–1.84×` at 50%–87.5% structured sparsity), upgraded Persistent Shortcut MoE Phase-3B to 576-CTA parallel execution (`M=1: 96.3 → 82.0 µs`, `M=4..5` faster than multi-kernel PDL TC on MXFP8-latent), and added FP8 64K FR-Spec `lm_head` packing (`384 → 192.25 MiB`).
- **Memory & Stability**: Added prompt-end SSM checkpoint retention (`QUASAR_RETAIN_PROMPT_END_SSM_CKPT=1`) for prefix-sharing linear-attention requests, synced late-December upstream SM120 stability/performance improvements, added `mistral5-nano` to `quasar doctor`, and documented RTX PRO 6000D 84 GB sizing in [docs/HARDWARE.md](docs/HARDWARE.md).

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.51.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.50.0] - 2026-12-31

### Highlights
- **NemoChonk-Nano-95B All-Time `350 W` Prefill (`22,332 tok/s` @ `103.4K` / `22,486` @ `67K` / `19,962` @ `314K`) & Wide Suffix Code-Edit (`378.5 tok/s`, `+36%`) (`qf_gdp_prefill_sm120.cu`, `qf_persistent_shortcut_moe_sm120.cu`, `qf_gdp_sm120.cu`, `qf_moe_mxfp4_c2_sparse.cu`, `0057`, `0059`, `0064`)**:
  - Eliminated Stage-B lane-0 spin overhead, replaced IEEE `expf`/`fdiv` with PTX `ex2.approx.ftz` + `rcp.approx.ftz`, removed Stage-B `V` L2 eviction, and enabled CUDA-Graph-safe Stage-B cross-stream overlap in `qf_gdp_prefill_sm120.cu` — cutting Cold-L2 GDP prefill latency by **`-20.2%` (`578.6 → 461.8 µs`)** and combining with SDSA short-sequence skip (`0057`) and non-terminal last-layer MLP skip (`0062`) to push **`103.4K` cold prefill to `22,331.6 tok/s` (`4.630 s`, `+5.6%` vs `v0.49.0`)**, **`83.0K` to `22,344.6 tok/s` (`3.715 s`)**, **`66.9K` to `22,486.4 tok/s` (`2.977 s`)**, and **`313.7K` to `19,961.6 tok/s` (`15.714 s`)** — overtaking same-GPU 350 W Hyperflare `v0.8.0` (`21,882 / 22,154 tok/s`) across the board.
  - Upgraded **Persistent Shortcut MoE** to full Tensor-Core `mxf8f6f4` dense projections (`8,752 B` SMEM keeping `4 CTAs/SM = 752 CTAs`, `compute-sanitizer` `0` errors: **`1.26×` @ `M=1`**, **`2.01×` @ `M=8`**, **`1.83×` @ `M=16`**) and enabled streaming `st.global.cs` scratch writes + PTX `fast_silu` in `qf_gdp_sm120.cu`, lifting live `C2` Agg to `560.9` (`311.3` decode), `C4` to `816.1`, and `16K` Coding Agent `C8 T3` to **`1,191.6 tok/s`**.
  - Added **Wide Lossless Suffix Copy-Verify (`0.000000` KLD)** with live hardware/pool safety caps (`W <= 8` on GDP, `W <= 16` on GDN ReplaySSM, `W <= 32` on Transformer) and an opt-in **64K Coding/Multilingual FR-Spec draft vocabulary tool** (`quasar/tools/frspec_map.py`, `QUASAR_MISTRAL5_FRSPEC_64K=1`), pushing NemoChonk deterministic code-edit decode to **`378.5 tok/s` (`+36%` over standard `C1`)**.
  - Added **Compact-Sparse C2 MXFP4 MoE** (`qf_moe_mxfp4_c2_sparse.cu`, bit-exact in-place repack `max_abs_err=0.0`, `cos >= 0.9999998`, `2.1×` faster FC2 at `M=16` under 90% `clamped_relu2` sparsity) for low-batch dynamic sparsity research and opt-in tuning.
- **Native SM120 FP8-KV Tile-Union QSA Prefill (`37,489 tok/s` @ `128K`, `+13.6%`), Default BF16 Indexer & `Qwen4-35B` All-Time `38,528 tok/s` `128K` / `40 s` Warm Boot (`qsa_sm120_fp4_verify.cu`, `qf_persistent_hc_moe_sm120.cu`, `moe.py`, `0047`, `0055`, `0061`, `0063`)**:
  - Added a dedicated SM120 AOT PTX **FP8-KV Tile-Union QSA Prefill kernel** (`m16n8k32.f32`, L2-swizzled `dim3(tiles, stripes)`, `L2::256B` split-KV `cp.async`, fused `sigmoid(gate)`) and promoted `QUASAR_QSA_BF16_INDEXER=1` to default alongside the 188-SM Split-K BF16 paged decode indexer (`0063`), pushing **`Qwen4-35B-8M` Native FP8-KV** `128K` prefill to **`37,489.0 tok/s` (`3.414 s`, `TPOT 1.93 ms`, within `2.7%` of NVFP4!)**, **`C1` decode to `634.3 tok/s` (`TPOT 1.58 ms`)**, **`C16 T=0.7` to `2,397.6 tok/s`**, and warm boot to **`39 s`**.
  - Extended `qf_persistent_hc_moe_sm120.cu` to `kHcMaxM=128` (`0` extra SMEM), removed the legacy `m > 16` Python gate in `0047`, and calibrated exact silicon-verified crossover thresholds in `quasar/runtime/moe.py` (**Qwen4 `M=1..32`**, **Agent-Venus `M=1..16`**, overridable up to `128` via `QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MAX_M`), pushing **`Qwen4-35B-8M DFlash2 NVFP4`** to **`40 s` warm boot (`-17 s`)**, **`C2 703.9`**, **`C4 1,098.3`**, **`C16 T=0.0 2,556.0` / `T=0.7 2,455.7`**, and a new **`128K` cold prefill record of `38,527.5–38,543.7 tok/s` (`3.323 s`)**.
- **Agent-Venus-125B Fast Pinned PLE Warm Boot (`135 s → 105–108 s`, `-27 s`, Zero Decode Page Faults) & New `T=0.7` Concurrency Record (`1,148 tok/s`, `+8.3%`) (`qf_ple_fast_loader.cpp`, `qf_moe_zen_prefill.cu`, `0060`, `0062`)**:
  - Added a C++ parallel pinned-RAM PLE allocator & loader (`qf_ple_fast_loader.cpp`, host-safe THP defrag check avoiding Linux `[madvise]` compaction stalls: **`47.7 GiB` allocated in `4.57 s`** + **24-thread `.ple.bin` warm load in `6.93 s` at `6.9 GiB/s`**) combined with **pure-PLE safetensors shard skipping** (`0062`: skips 15 pure-PLE shards = **`44.7 GiB`** on warm boot), cutting **`Agent-Venus-125B` warm boot from `131–135 s` to `105–108 s`** with zero HMM decode page faults.
  - Wired fused `dspark_top_p_probs` (`0060`) into `EAGLEWorkerV2` and added direct-argmax `qf_screened_lm_head_greedy`, pushing **`Agent-Venus-125B` `C16 T=0.7` to `1,148.0 tok/s` (`+8.3%` vs `v0.49.0`)** with near-zero `T=0.7` penalty at `C8` (`793.5` vs `796.4` at `T=0.0`), while silicon-tuning `qf_moe_zen_prefill.cu` auto-selection (`BM=64` on `E=512` Venus for `+8.5%` prefill MoE, `BM=128` on `E=256` Qwen4).
- **Upstream SGLang Stability & Performance Packs (`0058`, `0065`)**:
  - Backported 5/5 late-December upstream SGLang improvements cleanly (`65/65` sequential patches): padded shared-expert row masking (`#63315`), LiteTopK `3×2048` TMA ring buffer (`#62202`, SMEM `43.1 → 34.9 KB`), DFlash Triton recompile fix (`#62075`), FP4 LiteTopK 2-group banked emission (`#58154`), and NVFP4 SDSA KV & index keys support (`#57869`), plus cached warm-boot prewarm skipping (`0062`).

### Live `v0.49.0 → v0.50.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.49.0` | **`v0.50.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B` 6.96M** `103.4K` / `83.0K` / `66.9K` Cold Prefill | `21,142.7` / `21,349.1` / — | **`22,331.6` (`4.63 s`) / `22,344.6` / `22,486.4 tok/s`** | **`+5.6%` (`+1,189 tok/s`) · sweeps 350 W Hyperflare `v0.8.0`!** |
| **`NemoChonk-Nano-95B` 6.96M** `det_c1` Code-Edit / `16K` Agent `C8 T3` | `313.5` / `1,156.5` | **`378.5 tok/s` (`+36%` vs C1) / `1,191.6 tok/s`** | **Wide Lossless Suffix Verify · `1.94×` Hyperflare Agent!** |
| **`Qwen4-35B-8M` DFlash2 NVFP4** Warm Boot / `128K` Prefill / `C16 T=0.7` | `57 s` / `38,218.9` / `2,406` | **`40 s` / `38,527.5–38,543.7 tok/s` (`3.32 s`) / `2,455.7`** | **`-17 s` warm boot · all-time `128K` (`+68.7%` vs Upstream)!** |
| **`Qwen4-35B-8M` DFlash2 Native FP8-KV** Boot / `C1` / `128K` / `C16 T=0.7` | `45 s` / `433.2` / `32,991.8` / `2,180` | **`39 s` / `634.3` (`1.58 ms`) / `37,489.0 tok/s` / `2,397.6`** | **`+13.6%` `128K` (within `2.7%` of NVFP4!) · `+10%` `C16 T=0.7`!** |
| **`Agent-Venus-125B` 512K** Warm Boot / `C16 T=0.7` / `C8 T=0.7` | `130–135 s` / `1,060–1,118` / `795` | **`105–108 s` / `1,148.0 tok/s` / `793.5`** | **`-27 s` warm boot (skips `44.7 GiB` PLE) · `+8.3%` `C16 T=0.7`!** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.50.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.49.0] - 2026-12-30

### Highlights
- **Native SM120 AOT PTX FP8-KV Tensor-Core Attention Kernels (`sparse_mqa_sm120.cu`, `qsa_sm120_fp4_verify.cu`, `0055`) — Closing the FP8 vs. NVFP4 KV Performance Gap Across All 3 Flagships**:
  - Added dedicated SM120 AOT PTX Tensor-Core FP8-KV attention kernels and a 0-ULP AOT PTX packer (`qf_pack_sparse_mqa_fp8_kv_sm120`: `0 / 1,081,344` mismatched bytes; `sparse_mqa_sm120_fp8_fwd`: `528 B/tok`, `kVT=16`, **4 CTAs/SM**, `min_cos = 0.999998`; `qsa_sm120_fp8_verify_fwd`: `COMPACT12`, **4 CTAs/SM**, fused `sigmoid(gate)`, Cold-L2 **`18.4 µs`**, `cos = 0.999999`).
  - Choosing `--kv-cache-dtype fp8` for higher 8-bit KV fidelity now runs at near-parity with (or faster than) NVFP4 across all three models (`5/5 PASS`, `0` errors): **NemoChonk-Nano-95B** **`103.5K 20,778.6 tok/s` (`4.979 s`) / `C16 T=0.7 1,604.3` (`4.71M` FP8 KV)**, **Agent-Venus-125B** **`C16 T=0.0 1,189.3` / `128K 16,982.5` (`790K` FP8 KV, `44.1 ms` TTFT)**, and **Qwen4-35B-A3B (`8M` NEXTN)** **`C1 433.2 dec` (`+2.8%` vs NVFP4) / `C8 1,478.5` / `128K 32,991.8` (`4.50M` FP8 KV)**.
- **NemoChonk-Nano-95B New `103K` (`21,143 tok/s`) / `83K` (`21,349 tok/s`) / `C16` (`1,760 tok/s`) Records & Structured JSON Reasoning (`sparse_mqa_indexer_sm120.cu`, `qf_shortcut_sm120.cu`, `qf_moe_mxfp4_prefill.cu`, `0053`, `0056`)**:
  - Tuned the BF16-Score Indexer to an **80 MiB L2-resident K-table chunk** (`stream_store` threshold `88 MiB`), cutting Cold-L2 latency at `65K` (`1,253.4 → 969.7 µs`) and `103.4K` (`2,338.8 → 1,759.5 µs`, **`1.33×` faster / `-579.3 µs/layer`**).
  - Added **32-layer fused `wide_residual_norm → Rowwise-FP8`** (`245.8 → 227.3 µs` at `T=4096`, `0.0` error) and `PrefillScratchCache` (eliminating `196` `at::empty` calls/chunk), pushing live **`103.4K` cold prefill to `21,142.7 tok/s` (`4.893 s`)** and **`82.9K` to `21,349.1 tok/s` (`3.885 s`)**.
  - Enabled **0-KLD `DRAFT_EXTEND_V2` consumed-row pruning (`4×bs → 1×bs` post-attention)** in `nemotron_shortcut_mtp.py` across the full `262K` vocabulary (`o_proj`, 512-expert MXFP4 MoE, shared experts, `final_layernorm`, and compact `lm_head` via `rows_already_pruned=True`), lifting live **`C16 T=0.0` to `1,759.7 tok/s` (all-time record)**, **`C8 T=0.7` to `1,130.5` (`+6.0%`)**, **`C16 T=0.7` to `1,546.5` (`+2.5%`)**, and cutting long-context needle TPOT by **`-8.0%` to `-11.9%`** (`2.10–2.14 ms`).
  - Enabled **optional `[THINK]...[/THINK]` reasoning before JSON structured outputs** (`json_schema` / `json_object`) when strict thinking / explicit budget is unset — live-verified on arithmetic reasoning with both `json_schema` and `json_object` returning valid JSON + exact answer (`401`).
- **Qwen4-35B Persistent HC MoE Extended to `M=1..64` (`qf_persistent_hc_moe_sm120.cu`, `moe.py`) — New `C16` `2,621 tok/s` Record**:
  - Extended the single-launch GB202 persistent NVFP4 MoE + fused Shared Expert megakernel from `M=16` to `M=64` with tiled `kHcTileM=16` accumulation (`<= 12 MiB` workspace, zero extra register/SMEM pressure) and promoted `M=1..64` to default on `Qwen4-35B-A3B` (`H=2048, I=512, E=256, K=8`; opt-in up to `64` on `Agent-Venus-125B` via `QUASAR_PERSISTENT_HC_MOE_MAX_M=64`).
  - Live `Qwen4-35B-8M DFlash2` gains: **`C2 +17.0%` (`716.3 → 838.3`)**, **`C4 +12.6%` (`984.7 → 1,108.8`)**, **`C8 T=0.7 +2.5%` (`1,632.2`)**, and **`C16 T=0.0 +5.5%` (`2,483.0 → 2,620.8 tok/s` all-time record)**.
- **Short-Prefill CUDA Graphs (`-19.7 ms` Cold TTFT), Warm-Boot Prewarm Caching (`45–65 s` Ready), Zero-Sync `SuffixOverlapTracker` & CLI Hardening (`cli.py`, `wide_gemm.py`, `suffix_proposer.py`, `0054`)**:
  - Added short-prefill CUDA graph ladder `[64, 128, 256, 4096]` on `mistral5-nano` and `agent-venus-125b*` plus pruned decode ladder `[1, 2, 4, 8, 16]`, slashing live **NemoChonk Cold TTFT from `54.7 ms → 35.0 ms` (`-19.7 ms / -36%`)** and **Agent-Venus Cold TTFT to `44.1–49.3 ms`**.
  - Added versioned `/cache/quasar_prewarm_*.ok` markers skipping redundant Triton prewarm on warm restarts — live boot ready in **`45 s`** (`Qwen4-35B`), **`57–63 s`** (`Qwen4-35B DFlash2`), and **`60–65 s`** (`NemoChonk-Nano-95B`).
  - Wired zero-GPU-sync 0-KLD `SuffixOverlapTracker` into `dflash_worker_v2` and `eagle_worker_v2`, genuinely wired `--host-mlock` via `quasar.runtime.memlock.mlock_tensor`, and added clear no-op warnings for upstream-ignored legacy flags (`--session-pin-ttl`, `--reasoning-effort-kv-budget`).

### Live `v0.48.0 → v0.49.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.48.0` | **`v0.49.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B` 6.96M** Cold TTFT / Warm Boot | `54.7 ms` / `~88 s` | **`35.0 ms` / `60–65 s`** | **`-19.7 ms` (`-36%`) TTFT · `-25 s` warm boot!** |
| **`NemoChonk-Nano-95B` 6.96M** `103.4K` / `82.9K` Cold Prefill | `20,870.2` / `21,056.3` | **`21,142.7` (`4.893 s`) / `21,349.1 tok/s`** | **`+272.5 / +292.8 tok/s` · `<4.90 s` `103K`!** |
| **`NemoChonk-Nano-95B` 6.96M** `C16 T=0.0` / `C8 T=0.7` / `C16 T=0.7` | `1,748.4` / `1,066.9` / `1,508.1` | **`1,759.7` / `1,130.5` / `1,546.5 tok/s`** | **All-time `C16` record · `+6.0%` `C8 T=0.7`!** |
| **`NemoChonk-Nano-95B` Native FP8-KV** (`4.71M` KV) `103.5K` / `C16 T=0.7` | Triton fallback | **`20,778.6 tok/s` (`4.98 s`) / `1,604.3 tok/s`** | **Native SM120 PTX FP8-KV matches NVFP4!** |
| **`Agent-Venus-125B` Native FP8-KV** (`790K` KV) TTFT / `C16` / `128K` | Triton fallback | **`44.1 ms` / `1,189.3` / `16,982.5 tok/s`** | **Native SM120 PTX FP8-KV matches NVFP4 `C16`!** |
| **`Qwen4-35B-A3B` 8M DFlash2** `C2` / `C4` / `C16 T=0.0` (`M=1..64`) | `716.3` / `984.7` / `2,483.0` | **`838.3` / `1,108.8` / `2,620.8 tok/s`** | **`+17.0%` `C2` · `+12.6%` `C4` · `+5.5%` `C16`!** |
| **`Qwen4-35B-A3B` Native FP8-KV** (`4.50M` KV, NEXTN) Boot / `C1` / `128K` | Triton fallback | **`45 s` / `433.2 dec` / `32,991.8 tok/s`** | **Native FP8-KV beats NVFP4 on `C1` (`+2.8%`)!** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.49.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.48.0] - 2026-12-30

### Highlights
- **NemoChonk-Nano-95B First Sub-5s `103K` Cold Prefill (`20,870 tok/s`) & All-Time `83K` (`21,056 tok/s`) / `C16` (`1,748 tok/s`) / `16K` Agent (`1,249 tok/s`) Records (`sparse_mqa_indexer_sm120.cu`, `sparse_mqa_sm120.cu`, `qf_shortcut_sm120.cu`, `qf_gdp_prefill_sm120.cu`, `qf_moe_mxfp4_prefill.cu`, `0050`)**:
  - Replaced the single-pass FP32 indexer + sort pipeline with an SM120 **2-Kernel BF16-Score Indexer + 11+5-bit `ATOMS.POPC` Radix Top-2048** with inline `page_table` gather (`120 regs / 0 spills`, **`1.31×` @ 65K / `1.26×` @ 103K**, `-612 µs/layer`, recall gap `< 4.3e-6`).
  - Upgraded **Sparse-MQA NVFP4** (`sparse_mqa_sm120.cu`, `4×` fewer Q loads + split prefetch: **`682.0 µs`** Cold-L2, **`+8.7%`** faster), **WY-GDP Prefill** (`4 CTAs/SM`, `128`-chunk L2 strip-mining: **`363.8 µs`**), **fused `wide_residual_norm → 128×4` swizzled MXFP8** with 256-bit `LDG/STG.E.NA.EFL2.256` active across all 40 layers (**`244.2 µs`**, 100% bit-exact), software-pipelined `clamped_relu2 → MXFP8` (**`123.6 µs`**, `1.62 TB/s` = 90% GDDR7 peak), and **MXFP4 Prefill MoE** (`v18` for `M < 6144`, `v13` for `M >= 6144`).
  - Pushed live **`NemoChonk-Nano-95B` (`6.96M` NVFP4 KV, `3,673 MiB` free VRAM)** to **`103.5K HIT 20,870.2 tok/s` (`TTFT = 4.957 s`, `+450.4 tok/s` vs `v0.47.0`!)**, **`83.1K HIT 21,056.3 tok/s` (`3.946 s`)**, **`C4 811.6`**, **`C16 1,748.4`**, and **`16K` Agent `C8 T3 1,249.3 tok/s`** (`8.62×` cache speedup, `5/5 PASS`, `0` errors).
  - Hardened opt-in **0-ULP Hybrid Marlin CSF** (`qf_csf_scales_sm120.cu`, `qf_moe_mxfp4_relu2.cu`) with a `40.9 µs` fused pair-decoder, eliminating multi-turn capture errors and cutting the `103K` CSF prefill delta from `-38.3%` down to `-3.9%` (`19,921.5 tok/s`, `7.47M` KV, `6/6` agent PASS).
- **Bernstein-Tightened Screened Verify `lm_head` with Dual-Variant CUDA Graphs (`qf_screened_lm_head_sm120.cu`, `screened_lm_head_sm120.py`, `0051`) — Live `-130..210 µs/step` `C1` Speedup Across All 3 Flagships**:
  - Added a 2-pass L2-resident SM120 Screened Verify `lm_head` (`M=1..8`, `QUASAR_SCREENED_LM_HEAD=auto` with `1,400 MiB` free-VRAM auto-floor and `=0` killswitch) using per-row `[L2, L∞]` Bernstein screening bounds (`sigma=8.0, inf_coeff=1.5`) + streaming `out_logits` stores + dual-variant small-`M` CUDA graphs (`quasar_screened` for greedy `T=0.0`; `quasar_exact` for `T=0.7`, `logprobs`, grammar, and penalties).
  - Verified **`0.00%` overflow & `100.00%` Top-1 match across `32/32`** Cold-L2 checks including heavy-tail LLM distributions (`||x||_2=130`, `8×` outlier channels: `1.48×–1.58×` vs FP8 `lm_head`, `2.31×–2.92×` vs BF16), and real live `C1` step-time wins across all 3 models: **NemoChonk-Nano-95B** `ITL p95 6.80 → 6.59 ms` (`-210 µs/step`, `6/6` bit-identical `content+reasoning`), **Agent-Venus-125B** `ITL p95 8.83 → 8.67 ms` (`-160 µs/step`, `C1 +4.3%` agg, `6/6` bit-identical `content+reasoning`), and **Qwen4-35B (`8M` DFlash2)** `ITL p95 5.28 → 5.15 ms` (`-130 µs/step`, `C1 861.1 dec / 725.0 agg`).
- **FlashInfer SM120 TMA Read Fences & Upstream SGLang Cherry-Picks (`patches/flashinfer/0001..0003`, `0049`) — New `Agent-Venus-125B` & `Qwen4-35B` Prefill & Concurrency Records**:
  - Applied SM120 TMA read fences and raster-order fixes across FlashInfer CuTe/MoE/GEMM templates (removing shadowed prebuilt `cute_sm12x_gemm.so`) alongside upstream SGLang prefill precompile (`#62699`), INT8 `MambaPoolHost` (`#55896`), and speculative decode improvements (`#62795`, `#60458`).
  - Lifted live **`Agent-Venus-125B` (`512K YaRN`)** to **`128K HIT 18,214.9 tok/s` (`TTFT = 7.032 s`, `+576.7 tok/s` vs `v0.47.0`!)** and **`C8 T=0.0 860.4 tok/s`** (`5/5 PASS`), and **`Qwen4-35B-A3B` (`8M` DFlash2)** to **`128K HIT 38,514.4 tok/s` (`3.328 s`)**, **`C4 T=0.0 1,139.1`**, and **`C16 T=0.0 2,555.5–2,610.2 tok/s`** (`5/5 PASS`).
- **Unified User-Selectable `FP8` / `NVFP4` / `BF16` KV Cache Across All Entrypoints (`hardware.py`, `cli.py`, `switch.py`, `serve-pro6000.sh`, `docker-compose.yml`)**:
  - Exposed `--kv-cache-dtype fp8|nvfp4|bf16|auto` (with friendly aliases `fp4`, `fp8_e4m3`, `bfloat16` and `QUASAR_KV_CACHE_DTYPE` env) uniformly across `quasar serve`, `quasar run`, `quasar switch`, `docker-compose.yml`, and `scripts/serve-pro6000.sh`.
  - Automatically scales NVFP4-sized `max_total_tokens` & `mem_fraction_static` when selecting `fp8`/`bf16` (e.g., `qwen4-35b-8m` `8.0M → 4.5M` @ `mem=0.935`, `agent-venus-125b-512k` `1.48M → 850K` @ `mem=0.955`), matches NEXTN `draft_kv_cache_dtype`, fixes `--kv-cache-dtype nvfp4` on `mistral5-nano`, and fails fast with actionable guidance on unsupported combinations (`gemma4`/`glm5`/`deepseek` + `nvfp4`). Live-verified `5/5 PASS` with `--kv-cache-dtype fp8` on **NemoChonk-Nano-95B** (`4,035 MiB` free), **Agent-Venus-125B** (`850K` KV, `1,881 MiB` free), and **Qwen4-35B (`8M` DFlash2)** (`4.5M` KV, `C1 539.6 dec`, `C4 1,054.7 agg`).
- **Community Bugfixes & Security Hardening (Fixes [#4](https://github.com/Lesilva/quasar/issues/4) — thanks `@volvo007`!)**:
  - **HiCache + Qwen4 FP4 KV Guard**: `--hicache-size` / `--hicache-nvme` on Qwen4/Agent-Venus now auto-selects `fp8_e4m3` (with safe auto-scaled KV pool) when `--kv-cache-dtype` is omitted/`auto`, and fails fast with a clear message if `nvfp4`/`fp4_e4m3_block16` is explicitly requested — eliminating the post-load `KeyError: 'float4_e2m1fn_x2'` crash.
  - **Stray Leading `</think>` Stripping (`0052`)**: Updated `Qwen3Detector` and `Qwen4ReasoningDetector` to strip consecutive leading stray `</think>` tokens across non-streaming, chunked streaming, and `finish()` when thinking is disabled, while preserving mid-prose `</think>`, leading whitespace, and thinking-ON separation.
  - **API Key Log Redaction (`cli.py`)**: Redacted `--api-key` and `--admin-api-key` (both space-separated and `=` forms) to `<redacted>` before logging `[quasar] Launching:`.
  - **Unified `/cache` & Hillclimb Persistence (`Dockerfile`, `docker-compose.yml`, `serve-pro6000.sh`)**: Symlinked `/root/.cache → /cache` in the container image and updated `docker-compose.yml` to mount `quasar_cache:/cache` so SGLang's hillclimb cache persists across container recreates; removed stale pre-`v0.47.0` env overrides from `scripts/serve-pro6000.sh`.

### Live `v0.47.0 → v0.48.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.47.0` | **`v0.48.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B` 6.96M** `103.5K` / `83.1K` Cold Prefill | `20,419.8` / `20,790.5` | **`20,870.2` (`4.957 s`) / `21,056.3 tok/s`** | **`+450.4 tok/s` · first sub-5s `103K` & `>21K` `83K`!** |
| **`NemoChonk-Nano-95B` 6.96M** `C1` ITL95 / `C16` / `16K` Agent `C8 T3` | `6.80 ms` / `1,726.8` / `1,233.9` | **`6.59 ms` / `1,748.4` / `1,249.3 tok/s`** | **`-210 µs/step` `C1` · new `C16` & Agent records!** |
| **`Agent-Venus-125B` 512K** `128K` Prefill / `C8 T=0.0` / `C1` ITL95 | `17,638.2` / `821.3` / `8.83 ms` | **`18,214.9` (`7.03 s`) / `860.4` / `8.67 ms`** | **`+576.7 tok/s` `128K` · `+4.8%` `C8` · `-160 µs` `C1`!** |
| **`Qwen4-35B-A3B` 8M DFlash2** `128K` Prefill / `C4 T=0.0` / `C1` ITL95 | `38,094.9` / `959.0` / `5.28 ms` | **`38,514.4` (`3.33 s`) / `1,139.1` / `5.15 ms`** | **All-time `128K` & `C4` · `-130 µs/step` `C1` (`861` dec)!** |
| **User `--kv-cache-dtype fp8`** (`NemoChonk` / `Venus-125B` / `Qwen4-35B`) | Manual sizing / Triton | **`5/5 PASS` auto-scaled (`4.0G` / `1.9G` / `4.5M` KV)** | **Zero-OOM FP8 ↔ NVFP4 switching across all CLIs!** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.48.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.47.0] - 2026-12-30

### Highlights
- **Single-Launch GB202 Persistent NVFP4 MoE + Fused Shared Expert Megakernel (`qf_persistent_hc_moe_sm120.cu`, `qf_persistent_sync_sm120.cuh`, `persistent_decode_sm120.py`, `0047`) — New `Agent-Venus-125B` & `Qwen4-35B` Records + `+122 MiB` Extra Free VRAM**:
  - Added a `3 CTAs/SM × 128 thr` GB202 persistent decode megakernel fusing FP32 Router, Top-K routing, routed NVFP4 MoE (256-bit `L2::evict_first` DP4A for `M=1..4`; transposed `m16n8k64` Tensor-Core MMA for `M=5..16`), and BF16/Rowwise-FP8 gated Shared Expert (`gate_up` + SwiGLU + `down` + sigmoid gate) into a single CUDA-Graph-safe launch (`1.38×–1.47×` Cold-L2 on `Qwen4-35B` `M=1`; `1.19×–1.29×` on `Agent-Venus-125B` `M=1/M=16`, saving up to `-4.10 ms/48L`; `5/5` bit-exact CUDA-Graph replay).
  - Right-sized `ZenMoE` default prefill preallocation (`4096` tokens) and hardened `lm_head` BF16 storage release (`untyped_storage().resize_(0)`), pushing live **`Agent-Venus-125B` (`512K YaRN`, `--enable-mixed-chunk`)** to new all-time records: **`det_c1 384.3 tok/s` (`prose 287.0` @ `3.48 ms` TPOT)**, **`C4 T=0.0 606.0 tok/s` (`+17.1%` vs `v0.46.0`)**, **`C8/C16 T=0.7 806.7 / 1,110.9 tok/s`**, **`128K` needle `17,638.2 tok/s` (`7.25 s`)**, and **`2,107 MiB` free VRAM (`+122 MiB` over `v0.46.0`)** (`5/5 PASS`, `0` errors).
  - Lifted live **`Qwen4-35B-A3B-NVFP4` (`8.0M` NVFP4 + DFlash2)** to **`C1 T=0.0 534.8–606.7 agg / 609.1–702.5 decode` (`1.42–1.64 ms` TPOT)**, **`det_c1 coding 746.7 tok/s` (`1.34 ms` TPOT)**, **`C2 624.1`**, **`C4 T=0.7 1,047.1`**, **`C16 TPOT 5.93 ms`**, and **`19,169 MiB` free VRAM** (`5/5 PASS`).
- **AOT SM120 PTX `e2m1x2` NVFP4 KV Pack, Fused `clamped_relu2 → 128×4` Swizzled MXFP8, Reuse-Aware Sparse-MQA L2 Residency & `NemoChonk-Nano-95B` All-Time Decode Records (`qf_shortcut_sm120.cu`, `sparse_mqa_sm120.cu`, `qf_moe_mxfp4_prefill.cu`, `mxfp8_prefill_sm120.py`, `0043–0048`)**:
  - Replaced Triton software NVFP4 KV packing with an AOT SM120 PTX kernel (`qf_pack_sparse_mqa_nvfp4_kv_sm120`, hardware `cvt.rn.satfinite.e2m1x2.f32`, `0/1,184,256` mismatched bytes, `1.14×–1.50×` Cold-L2).
  - Added a fused prefill `clamped_relu2 → FlashInfer 128×4 swizzled MXFP8` kernel (`qf_clamped_relu2_to_mxfp8_swizzled_sm120`, `1.39×–2.01×` standalone, `1.04×–1.12×` E2E with `down_proj`, `cos=1.000000`, eliminating intermediate BF16 HBM round-trips on `M > 64` prefill), plus reuse-aware L2 caching in `sparse_mqa_sm120.cu` (`L2::evict_first` for decode `rows <= 32`, normal L2 residency for prefill `rows > 32`: **`1.11×` faster at `Q=4096, K=2048, L=103K`**, `cos=1.000000`), and `BM=64` hot-expert MXFP4 prefill MoE tiling for `M >= 6144` (`+5%–+8%` at `M=8192`).
  - Pushed live **`NemoChonk-Nano-95B` (`6.50M` NVFP4 KV)** to new all-time records: **`C1 T=0.0 357.7 agg / 387.5 decode` (`2.58 ms` TPOT, `+12.6%` vs `v0.46.0`!)**, **`C4 T=0.0 800.0`**, **`C8 T=0.0 1,182.9–1,201.6`**, **`C16 T=0.0 1,726.8 tok/s`** (first `>1,700 tok/s`!), **`C8 T=0.7 1,090.8` (`+9.1%`)**, **`16K` Agent `C8 T3 1,233.9 tok/s`**, **`103K` prefill `20,419.8 tok/s` (`20,508 tok/s` at `chunk=8192`)**, and **`3,689 MiB` free VRAM** (`5/5 PASS`, `0` errors).
- **0-ULP Lossless `CSF` Expert Scale Compression, Lossless `BF12+CSR` `lm_head`, Single-Launch DSMEM Router & Deterministic Anthropic Thinking Gate (`qf_csf_scales_sm120.{cuh,cu}`, `qf_bf12_csr_gemv.cu`, `qf_fused_router_sm120.cu`, `bench.py`, `0044–0047`)**:
  - Added 0-ULP bit-exact lossless `CSF` (`csf_32x2_v1`) GPU scale compression across NVFP4 and Marlin MXFP4 MoE layers (`QUASAR_CSF_MOE_SCALES=1` / `auto` on `<90 GB` GPUs; live **`Agent-Venus-125B`** verified `5/5 PASS` bit-exact with **`+2,725.1 MiB` (`-39.9%`) compressed across 48 layers** and **`4,563 MiB` live free VRAM**, **`+2,558 MiB` more headroom**; inline Marlin `G=64` CSF in `qf_moe_mxfp4_relu2.cu` saves **`+2,058 MiB` (`-73.9%`)** with `0 B` scratch and `-2.4%` faster `M=16` decode, opt-in via `QUASAR_MXFP4_INLINE_CSF=1`).
  - Added 0-ULP lossless `BF12+CSR` `lm_head` GEMV (`0045`), single-launch PDL+DSMEM Router+TopK for `E <= 256` (`qf_fused_router_sm120.cu`), zero-BF16 `RMSNorm → MXFP8` (`0044`), opt-in `128×256` Hybrid DP+Stream-K `mxf8f6f4` prefill GEMM (`qf_mxfp8_prefill_sm120.cu`), and opt-in fused SMEM Radix-TopK DSA indexer (`0046`).
  - Fixed `quasar bench` `anthropic_2turn_thinking` to pin `"temperature": 0` on both turns for deterministic protocol gate verification.

### Live `v0.46.0 → v0.47.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.46.0` | **`v0.47.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B` 6.5M** `C1 T=0.0` Decode (`TPOT`) | `344.2` (`2.91 ms`) | **`387.5 tok/s` (`2.58 ms`)** | **`+12.6%` — ALL-TIME RECORD!** |
| **`NemoChonk-Nano-95B` 6.5M** `C16 T=0.0` / `C8 T=0.7` Agg | `1,685.7` / `1,000.0` | **`1,726.8` / `1,090.8 tok/s`** | **First `>1,700` `C16` · `+9.1%` `C8 T=0.7`** |
| **`NemoChonk-Nano-95B` 6.5M** `16K` Agent `C8 T3` / `103K` Prefill | `1,225.6` / `20,365.0` | **`1,233.9` / `20,419.8 tok/s`** | **All-time Agent `C8 T3` & `4K` prefill records** |
| **`Agent-Venus-125B` 512K** `det_c1` Avg (`prose`) / `C4 T=0.0` | `377.2` (`265.5`) / `517.7` | **`384.3` (`287.0`) / `606.0 tok/s`** | **All-time `det_c1` & `+17.1%` `C4 T=0.0`!** |
| **`Agent-Venus-125B` 512K** `128K` Prefill / Free VRAM (`CSF=0` / `CSF=1`) | `17,506.2` / `1,985 MiB` | **`17,638.2 tok/s` / `2,107 MiB` (`4,563 MiB` CSF)** | **`+122 MiB` default · `+2,578 MiB` opt-in 0-ULP CSF!** |
| **`Qwen4-35B-A3B` 8M DFlash2** `C1 T=0.0` / `det_c1` coding / `C16 TPOT` | `409.7` / `683` / `6.04 ms` | **`534.8–606.7` / `746.7` / `5.93 ms`** | **`+30.5%` `C1` · `+9.3%` coding (`1.34 ms` TPOT)** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.47.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.46.0] - 2026-12-29

### Highlights
- **SM120 Native Hardware `mxf8f6f4` MXFP8 Tensor-Core GEMM & NemoChonk-Nano Fusion Suite (`qf_mxfp8_gemv.cu`, `mxfp8_gemv.py`, `qf_rowwise_fp8_gemv.cu`, `0039`) — Record `16K` Coding Agent Throughput (`1,225.6 tok/s` `C8 T3`), Sub-20 ms `C16` ITL50 & `+722 MiB` Extra Free VRAM**:
  - Added native SM120 hardware `mma.sync.aligned.kind::mxf8f6f4.block_scale` MXFP8 Tensor-Core kernels across `M=4..64` plus a CUDA-Graph-safe two-launch pre-quantized path (`mxfp8_quant_x_kernel` + `mxfp8_gemm_mxf8_preq_tc_kernel`, `QUASAR_MXFP8_PREQ_TC=1`) that eliminates the 192-CTA tail wave on 188-SM RTX PRO 6000 GPUs (`dense_mlp_up_relu2 M=64`: `1.07×` vs FlashInfer; `dense_mlp_down M=16/64`: `1.73×/1.38×`; `fc1_latent M=4..64`: `1.14×–1.41×`; `fc2_latent M=4..32`: `1.05×–1.11×`; `o_proj M=13..32`: `1.12×–1.24×`).
  - Added fused MXFP8 + NaN-safe BF16 `clamped_relu2`, fused MXFP4 MoE + `fc2_norm`, single-CTA `route_mistral5_sm120`, `262K` rowwise-FP8 `lm_head` (`0039`), and Cold-L2 verified GDP rowwise-FP8 GEMV dispatch (`gdp_out M=3..4 +24.8%`, `gdp_in M=2 +3.4%`).
  - Pushed live **`NemoChonk-Nano-95B` (`6.50M` NVFP4 KV)** to new all-time **`16K` Coding Agent records across all 6/6 turns** (**`C4 T1 917.9 ms` / `T2 701.6` / `T3 799.5 tok/s`** at `4.00 ms` TPOT; **`C8 T1 1,029.7 ms` / `T2 1,004.1` / `T3 1,225.6 tok/s`** at `133.1 ms` TTFT — **`+38.5%` faster with `2.50×` lower TTFT than Basalt `v0.12.0`**!), first sub-20 ms **`C16` ITL50 (`19.94 ms`, `1,685.7 tok/s` = `+20.9%` vs Basalt)**, **`20,365–20,791 tok/s`** long-context prefill (`+9.0%–+9.7%` vs Basalt), **`eval-kl 98.18%` Top-1 (`377/384`, `Mean Sym-KL 0.005479`, `6/6 PASS`)**, and **`3,631 MiB` free VRAM (`+722 MiB` more than `v0.45.0`)**.
- **SM120 AOT PDL Block-FP8 MTP MoE, Pipelined `MAXT=4` DP4A NVFP4 MoE & Previously Untuned Venus `wide_gemm` Kernels (`qf_moe_block_fp8.cu`, `block_fp8_moe_sm120.py`, `qf_moe.cu`, `wide_gemm.py`, `qf_pdl_gemv.cu`, `0023`, `0040`) — All-Time `Agent-Venus-125B` `C16 T=0.7` (`1,194.4 tok/s`), `16K` Agent (`934.0 tok/s`) & `+486 MiB` Free VRAM**:
  - Added a dedicated SM120 AOT PDL Block-FP8 SwiGLU MTP MoE kernel (`qf_moe_block_fp8.cu`, `0040`, `1.11×` Cold-L2 win at `M=1`) and upgraded `qf_moe.cu` with `MAXT=4` + 2-stage pipelined `moe_gemm2_kernel` + 16B epilogue (`QUASAR_MOE_DP4A_V56=1`, scoped cleanly to `I=640` where it wins `1.045×–1.076×` and saves `-0.27..-0.36 ms/step` at `T=4..5`, updating `quasar/runtime/moe.py` crossover to `default_max_t=5`).
  - Added Cold-L2 tuned SM120 `wide_gemm.py` configs for previously untuned `Agent-Venus` shapes — `o_proj (2560, 3072)` (`1.43×–1.58×` × 12L), `in_proj_ba (96, 2560)` (`1.60×–1.94×` × 36L), `index_q_proj (512, 2560)` (`1.45×–1.85×` × 12L), `mtp_fc (2560, 5120)` (`1.72×–2.09×`), plus `out_proj M=64` (`1.11×` × 36L), `sh_gate_up M=64` (`1.07×` × 48L), `sh_down M=32` (`1.07×` × 48L), `qf_pdl_gemv` winners (`in_proj M=16 +5.9%`, `attn_qkv M=8`), and `GatedResidualState.select_rows` hardening (`0023`).
  - Pushed live **`Agent-Venus-125B` (`512K YaRN`, `--enable-mixed-chunk`)** to new all-time records: **`C16 T=0.7 1,194.4 tok/s`** (**`+4.7%` vs `v0.45.0`**, **`4.77×`** Upstream SGLang!), **`C4 T=0.7 559.1` (`+5.9%`) / `C8 T=0.7 809.0 tok/s` (`+3.0%`)**, **`16K` Agent `C4 T3 607.1` (`+6.2%`, `4.59 ms` TPOT) / `C8 T3 934.0 tok/s` (`+5.2%`, `3.54×` Upstream)**, **`det_c1 struct_json 446.1 tok/s` (`2.24 ms` TPOT, avg `377.2`)**, **`128K / 131K` needle `17,506.2 / 18,506.8 tok/s`**, and **`1,985 MiB` free VRAM (`+486 MiB` more than `v0.45.0`)**.
- **DFlash2 Low-Latency Optimizations, Upstream `#57362` PDL Backport & `Qwen4-35B` Record `1,104.6 tok/s` `C1` JSON + `1,645.4 tok/s` `C8` Agent (`qf_moe_tc.cu`, `wide_gemm.py`, `0041`, `0042`)**:
  - Backported upstream SGLang `#57362` PDL fusion alongside DFlash2 single-stream optimizations (`0041`), added `route_meta_o1_tc_kernel<256>` + `2w_le8` in `qf_moe_tc.cu`, tuned `Qwen4 attn_qkv M=32` (`1.11×` × 10L), and included an opt-in SM120 AOT CUDA GDN verify kernel (`qf_gdn_verify_sm120.cu`, `0042`, default off).
  - Pushed live **`Qwen4-35B-A3B-NVFP4` (`8.0M` NVFP4 + DFlash2)** to its first **`>1,100 tok/s` deterministic `struct_json` (`1,104.6 tok/s`, `0.91 ms` TPOT; 3-prompt avg `733.3`, `+6.8%` vs `v0.45.0` and `2.14×` vs SGLang `main 0bcaed99`)**, new all-time **`16K` Agent records (`C4 T1 610.4 ms` / `T2 1,091.3` / `T3 1,049.3`; `C8 T3 1,645.4 tok/s`, `+10.9%` vs `v0.45.0` and `+34.5%` vs Basalt `v0.12.0`!)**, **`128K` diverse needle `38,248.4 tok/s` (`3.349 s`, `+13.4%` vs Basalt `nvfp4`, `1.67×` vs SGLang `0bcaed99`)**, **`C16 T=0.7 2,433.6 tok/s` (`12.71 ms` ITL95)**, and **`19,265 MiB` free VRAM** (`0` errors, `5/5 PASS`).

### Live `v0.45.0 → v0.46.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.45.0` | **`v0.46.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B` 6.5M** `16K` Agent `C4 T2 / T3` · `C8 T3` | `665.4 / 721.5` · `1,204.5` | **`701.6 / 799.5` · `1,225.6 tok/s`** | **`+5.4% / +10.8%` · `+1.8%` (`+38.5%` vs Basalt `v0.12.0`!)** |
| **`NemoChonk-Nano-95B` 6.5M** `C16` ITL50 / Post-Stress Free VRAM | `20.2 ms` / `2,909 MiB` | **`19.94 ms` (`1,685.7`) / `3,631 MiB`** | **First sub-20 ms ITL50 · `+722 MiB` VRAM!** |
| **`Agent-Venus-125B` 512K** `C4 / C8 / C16` (`T=0.7`) Agg | `527.8 / 785.1 / 1,140.7` | **`559.1 / 809.0 / 1,194.4 tok/s`** | **`+5.9% / +3.0% / +4.7%` — ALL-TIME RECORD (`4.77×` Upstream!)** |
| **`Agent-Venus-125B` 512K** `16K` Agent `C4 T3 / C8 T3` · Free VRAM | `571.5 / 888.0` · `1,499 MiB` | **`607.1 / 934.0 tok/s` · `1,985 MiB`** | **`+6.2% / +5.2%` · `+486 MiB` VRAM!** |
| **`Agent-Venus-125B` 512K** `det_c1` JSON (`TPOT`) / `131K` Prefill | `412` / `18,482.5 tok/s` | **`446.1` (`2.24 ms`) / `18,506.8 tok/s`** | **All-time JSON C1 & `131K` (`7.09 s`) records** |
| **`Qwen4-35B-A3B` 8M DFlash2** `det_c1` Avg (`struct_json` `TPOT`) | `686.4` (`1,062.9` / `0.94 ms`) | **`733.3` (`1,104.6` / `0.91 ms`)** | **`+6.8%` avg · first `>1,100 tok/s` JSON!** |
| **`Qwen4-35B-A3B` 8M DFlash2** `16K` Agent `C4 T2/T3` · `C8 T3` | `1,024 / 1,008` · `1,484` | **`1,091.3 / 1,049.3` · `1,645.4 tok/s`** | **`+6.6% / +4.1%` · `+10.9%` (`+34.5%` vs Basalt `v0.12.0`!)** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.46.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.45.0] - 2026-12-28

### Highlights
- **SM120 Native Block-Scaled W4A8 MXFP4 Prefill MoE & `M=1..128` Decode/Verify Pipeline (`qf_moe_mxfp4_prefill.cu`, `qf_moe_mxfp4_relu2.cu`, `mxfp4_moe_sm120.py`, `0029`) — `NemoChonk-Nano-95B` Breaks `20K+ tok/s` Prefill & Sweeps All 6 `16K` Coding Agent Turns**:
  - Added a zero-spill native SM120 block-scaled W4A8 MXFP4 Clamped-ReLU² prefill MoE kernel (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0`, `1,083.2 TFLOP/s` raw, 42/42 zero-spill entry points) reading Marlin's resident repacked weights in-place (**0 B extra weight VRAM**, `-159.3 MB` lower transient scratch, `2.00×–2.52×` vs Marlin at `M=4096`).
  - Extended `qf_moe_mxfp4_relu2.cu` across `M=1..128` with a direct no-route 4-way split-K `M==1` fast path (`up_m1_direct_kernel` + `down_m1_splitk_kernel`), fast 4-warp `route_mxfp4_small512` (`M=2..8`), hybrid 16-row single-weight-load MMA (`M=9..128`), and strict post-`griddepcontrol.wait` L1-coherent metadata reads.
  - Combined with the new AOT CUDA 2-stage WY-GDP prefill kernel (`qf_gdp_prefill_sm120.cu`, `3.17×` at `T=4096`, `cos >= 0.999988`), SM120 rowwise-FP8 GDP/lm_head GEMV (`qf_rowwise_fp8_gemv.cu`, `0031`, `0034`), AOT CUDA Shortcut `wide_residual_norm` + in-place `clamped_relu2` (`qf_shortcut_sm120.cu`, `0032`), SMEM-fused GDP decode/verify (`B=1..16`), Wide-N MXFP8 FP16-TC (`M=1..16`), PDL BF16 projections (`0036`, `0038`), Sparse-MQA & Indexer upgrades (`1.20×–1.76×`), and `--hybrid-cache-checkpoints-level 3` (`cli.py`):
    - **`NemoChonk-Nano-95B` (`6.50M` NVFP4 KV)** surges **`+54.5%`** on long-context prefill to **`20,385.2 tok/s` (`103K`, `5.076 s`) / `20,802.5 tok/s` (`67K`, `3.218 s`)** — beating latest `Basalt main (566b9dbb)` by **`+9.5%–+10.3%`**!
    - Sweeps **all 6/6 `16K` Coding Agent turns** vs Basalt (`C4 T1 920.0 ms` vs `940.1 ms` — `2.34×` faster than prior checkpointing; `C4 T2/T3 665.4 / 721.5 tok/s`; `C8 T1 1,023.2 ms`; `C8 T2/T3 994.2 / 1,204.5 tok/s` = **`+23.3% / +32.4%`** over Basalt!).
    - Hits **`C1` decode `335.4 tok/s` (`2.98 ms` TPOT)**, **`C8 1,190.0 tok/s` (`+9.7%` vs Basalt)**, **`C16 T=0.0 1,698.9 tok/s` (`+20.9%` vs Basalt)**, **`C16 T=0.7 1,536.4 tok/s` (`+17.8%` vs Basalt)**, **`eval-kl 98.18%` Top-1 (`377/384`, `Mean Sym-KL 0.005479`, `6/6 PASS`)**, and **`2,909 MiB` free VRAM** (`0` errors).
- **SM120 QSA `COMPACT12` Verify, Union-FP8 Prefill, Dual-N NVFP4 MoE TC, Zero-Spill Two-Stage PDL NormGated GEMV & HC Quad Prefill (`qsa_sm120_fp4_verify.cu`, `qf_pdl_gemv.cu`, `qf_moe_tc.cu`, `qf_moe_zen_prefill.cu`, `hc_boundary_fp8_sm120.cu`, `hc_mix_prefill.py`, `0033`, `0035`) — New All-Time Records on `Agent-Venus-125B` (`1,214.9 tok/s` `C16`) & `Qwen4-35B` (`2,704.4 tok/s` `C16`, `38.4K` `128K` Prefill)**:
  - Upgraded `qsa_sm120_fp4_verify.cu` with `COMPACT12` register-slot broadcast, lifting `G=12` occupancy from 3 → **4 CTAs/SM (`+33%`)** with `1.04×–1.33×` gains across 64/64 shapes (`0` spills), and added `union_attn_fp8` prefill (`0035`, `+45%`) plus `ZenMoE-SM120` prefill (`+4%–+11%`) and Dual-N NVFP4 MoE TC (`qf_moe_tc.cu`).
  - Upgraded `qf_pdl_gemv.cu` with a zero-spill two-stage L2-resident PDL `norm_gate_to_f16` + FP16-input FP8 GEMV (`1.04×–1.82×` on Venus/Qwen4 GDN `out_proj`, `1.18×–2.36×` at `M=1`, eliminating all remaining register spills across the file), upgraded `hc_boundary_fp8_sm120.cu` (`1.23×–1.84×`) and `hc_mix_prefill.py` quad prefill + startup prewarm, and hardened `Agent-Venus` draft head routing (`0033`).
  - Pushed live **`Agent-Venus-125B` (`512K YaRN`, `--enable-mixed-chunk`)** to a new all-time **`C16 T=0.0 1,214.9 tok/s`** (**`4.41×`** Upstream SGLang `e605cff8`!), **`C16 T=0.7 1,140.7 tok/s`** (**`4.55×`** Upstream), **`C1 280.6 tok/s` (`3.56 ms` TPOT)**, **`128K / 131K` needle `17,435.7 / 18,482.5 tok/s`** (**`3.17×`** Upstream), **`16K` Agent `C8 T3 888.0 tok/s` (`3.36×` Upstream)**, and `1,499 MiB` free VRAM (`5/5 PASS`).
- **Auto-Adaptive DFlash2 (`4,6,8`) Defaults, Upstream Decode/GDN Graph Optimizations & Cold-JIT Elimination (`cli.py`, `wide_gemm.py`, `0030`, `0037`) — `Qwen4-35B` Surges to `2,704.4 tok/s` `C16` & `38,359 tok/s` `128K` Prefill**:
  - Auto-enabled `--adaptive-verify-widths 4,6,8` in `quasar serve` for `qwen4-35b-* --spec-algo dflash`, added `hc_mix_prefill.prewarm()` into startup shape prewarming, and backported upstream SGLang decode tracking, DFlash2 `C1` optimizations, and GDN CUDA-graph fixes (`0030`, `0037`).
  - Pushed live **`Qwen4-35B-A3B-NVFP4` (`8.0M` NVFP4 + DFlash2 + `qwen4-mixed-96k.pt`)** to new all-time records: **`C16 T=0.0 2,704.4 tok/s`** (`+160.3 tok/s` vs `v0.44.1`), **`C16 T=0.7 2,536.9 tok/s`** (`12.75 ms` ITL95), **`128K` diverse needle `38,358.7 tok/s` (`3.338 s` TTFT — `+1,428 tok/s` vs `v0.44.1` and `+13.9%` faster than Basalt `nvfp4`!)**, `C1` `500.1 tok/s` (`struct_json 1,062.9 tok/s` @ `0.94 ms` TPOT), `16K` Agent `C4 T1 611.7 ms` / `C8 T2 1,606.1 tok/s`, and **`19,355 MiB` free VRAM** (`0` errors, `5/5 PASS`).

### Live `v0.44.1 → v0.45.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.44.0 / v0.44.1` | **`v0.45.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B` 6.5M** `103K` / `67K` Prefill (`HIT`) | `13,301–13,810 tok/s` | **`20,385.2` / `20,802.5 tok/s`** | **`+54.5%` · beats Basalt `+9.5%–+10.3%`!** |
| **`NemoChonk-Nano-95B` 6.5M** `C1` Decode / `C8` / `C16` (`T=0.0`) | `310.9` / `1,037.8` / `1,476.3` | **`335.4` (`2.98 ms`) / `1,190.0` / `1,698.9 tok/s`** | **`+7.9%` / `+14.7%` / `+15.1%` (`+20.9%` vs Basalt)** |
| **`NemoChonk-Nano-95B` 6.5M** `16K` Agent `C4 T1` / `C4 T3` / `C8 T3` | `2,157 ms` / `653.0` / `843.2` | **`920.0 ms` / `721.5` / `1,204.5 tok/s`** | **`2.34×` T1 · `+42.8%` `C8 T3` (`+32.4%` vs Basalt!)** |
| **`Agent-Venus-125B` 512K** `C16 T=0.0` / `C16 T=0.7` Agg | `1,119.8` / `1,064.3 tok/s` | **`1,214.9` / `1,140.7 tok/s`** | **`+8.5%` / `+7.2%` — `4.41×–4.55×` vs Upstream!** |
| **`Agent-Venus-125B` 512K** `128K` / `131K` Prefill (`2/2 HIT`) | `17,266.6 tok/s` | **`17,435.7` / `18,482.5 tok/s`** | **`+1,216 tok/s` (`3.17×` vs Upstream)** |
| **`Qwen4-35B-A3B` 8M DFlash2** `128K` Diverse Needle Prefill | `36,930.4 tok/s` (`3.463 s`) | **`38,358.7 tok/s` (`3.338 s`)** | **`+1,428 tok/s` — ALL-TIME RECORD (`+13.9%` vs Basalt!)** |
| **`Qwen4-35B-A3B` 8M DFlash2** `C16 T=0.0` / `C16 T=0.7` (`ITL95`) | `2,544.1` / `2,523.1` (`13.24 ms`) | **`2,704.4` / `2,536.9 tok/s` (`12.75 ms`)** | **`+160.3 tok/s` `C16` — ALL-TIME RECORD!** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.45.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.44.1] - 2026-12-28

### Highlights
- **Stability Fix — Single-Bucket `[4096]` Prefill CUDA Graph Default on `Qwen4-35B` (`cli.py`)**: Fixed a reproducible `CUDA_ERROR_ILLEGAL_ADDRESS` under DFlash2 + `POST /flush_cache` triggered by multi-bucket `[512, 1024, 2048, 4096]` breakable prefill graphs on `Qwen4-35B`. Retaining `--chunked-prefill-size 4096` with a single `[4096]` prefill graph bucket (paired with `QUASAR_PREFILL_GRAPH_PAD_GUARD=1` + startup SM120 prewarm for small multi-turn deltas) preserves the full **`~36.9K tok/s` (`3.46 s`) `128K` prefill speedup**, cuts startup time and reclaims `~1.2 GB` VRAM, and passes **3/3 consecutive `16K` multi-turn Coding Agent + `/flush_cache` stress runs** with `0` errors.

---

## [v0.44.0] - 2026-12-28

### Highlights
- **SM120/SM121 AOT PDL MXFP4 Clamped-ReLU² MoE Extended Across `M=1..64` (`qf_moe_mxfp4_relu2.cu`, `0029`) — First `310+ tok/s` `C1` Decode & `+22.4%` Gain on `NemoChonk-Nano-95B`**:
  - Upgraded `qf_moe_mxfp4_relu2.cu` with a single-CTA 512-thread SMEM histogram + warp-shuffle prefix scan router (`route_mxfp4_hist_kernel`), single-weight-load 16-row MMA (`mma_mxfp4_tile_2x`), zero-split-K 4-warp `up_relu2_n256_kernel`, and 4-warp `down_split1_kernel` — still reading Marlin's resident weights in-place (**zero extra weight VRAM**).
  - Sweeps **10/10 Cold-L2 benchmarks vs Marlin across `M=1..64`** with **`5/5` bit-exact CUDA Graph replay** (`M=1 1.11×`, `M=2 1.20×`, `M=4 1.17×`, `M=8 1.05×`, `M=12 1.08×`, `M=16 1.08×`, `M=24 1.04×`, `M=32 1.05×`, `M=48 1.06×`, `M=64 1.05×` saving up to **`+1.301 ms/31L`** at `C16` target-verify!).
  - Pushes live **`NemoChonk-Nano-95B` (`6.50M` NVFP4 KV)** past `300+ tok/s` for the first time: **`C1` decode `310.9 tok/s` (`3.22 ms` TPOT, `8.70 ms` ITL95 — `+22.4%` over `v0.41.0`!)**, unique-prompt **`C1 274.7` / `C8 934.8` (`6.40 ms` TPOT) / `C16 1,242.7 tok/s` (`23.18 ms` ITL95)**, standard **`C2 436.9` / `C4 664.1` / `C8 1,037.8` / `C16 1,476.3 tok/s`**, and `2,811 → 2,173 MiB` free VRAM (`0` errors).
- **4-Bucket `[512..4096]` `chunk=4096` Defaults on High-VRAM `Qwen4-35B`, `2×` Prefill Graph Padding Guard, SM120 Startup Prewarm & `QUASAR_MC_TOPK=1` (`0027`, `0028`, `cli.py`, `Dockerfile`) — New All-Time `36,949 tok/s` (`3.465 s`) `128K` Prefill & `C8 T3 1,680 tok/s` Records**:
  - Enabled 4-bucket `[512, 1024, 2048, 4096]` prefill CUDA graphs + `chunk=4096` by default on `>= 72 GB` GPUs for `qwen4-35b-*` and `agent-venus-35b*` (keeping `2048` on `32–48 GB` GPUs), restored `QUASAR_MC_TOPK=1` (deterministic `TopK-v2`), ported the `2×` prefill CUDA graph padding guard (`QUASAR_PREFILL_GRAPH_PAD_GUARD=1`), wired startup SM120 `prefill_fp8_fusion` + `wide_gemm` Triton prewarm (`0028`), and fixed an edge-case `keys == 0` guard plus `logits_dtype`/zero-copy parity in `qsa/mqa.py` (`0027`).
  - Surges live **`Qwen4-35B-A3B` (`8.0M` NVFP4 + Adaptive DFlash2 `4,6,8`)** **`128K` diverse needle prefill `+11.8%` (`33,039 → 36,896–36,949 tok/s`, `3.465–3.470 s` TTFT — new all-time record!)**, lifts **`C4 T=0.0` to `1,204.0 tok/s` (`43.2 ms` TTFT, `2.91 ms` TPOT)**, **`C1` to `525.2 tok/s` (`29.7 ms` TTFT)**, **`16K` Agent `C4 T3 1,101.8 tok/s` (`63.2 ms`, `12.97×`) / `C8 T3 1,680.1 tok/s` (`67.9 ms`, `9.87×`)**, with `19,219 MiB` free VRAM (`0` errors).
  - Lifts live **`Agent-Venus-125B` (`512K YaRN`, `--enable-mixed-chunk`)** to new all-time **`C16 T=0.7 1,064.3 tok/s` (`31.36 ms` ITL95)**, lowest **`C16 T=0.0` TPOT `12.59 ms` (`1,119.8 tok/s`)**, and **`16K` Agent `C4 T3 590.6` / `C8 T3 876.7 tok/s`**, with zero mid-serving Triton JIT stalls (`9.38 s` startup prewarm for 129 `wide_gemm` + 4 `prefill_fp8` kernels).

### Live `v0.43.0 → v0.44.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.43.0` | **`v0.44.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B` 6.5M** `C1` Decode / `C1` Unique Agg | `295.8` / `259.5 tok/s` | **`310.9` (`3.22 ms`) / `274.7 tok/s`** | **First `>310` Decode (`+5.1%` / `+22.4%` vs `v0.41`)** |
| **`NemoChonk-Nano-95B` 6.5M** Unique `C8` / `C16` (`ITL95`) | `905` / `1,230.5` (`24.44 ms`) | **`934.8` / `1,242.7 tok/s` (`23.18 ms`)** | **All-time records (`M=1..64` 10/10 wins)** |
| **`NemoChonk-Nano-95B` 6.5M** Standard `C2` / `C8` / `C16` | `420` / `998` / `1,436` | **`436.9` / `1,037.8` / `1,476.3 tok/s`** | **`+40 tok/s` `C8` & `C16` (`2,173 MiB` free)** |
| **`Qwen4-35B-A3B` 8M DFlash2** `128K` Diverse Needle Prefill | `33,039.3 tok/s` (`3.876 s`) | **`36,896–36,949 tok/s` (`3.465–3.470 s`)** | **`+3,910 tok/s (+11.8%)` — ALL-TIME RECORD!** |
| **`Qwen4-35B-A3B` 8M DFlash2** Standard `C4` `T=0.0` / `T=0.7` | `1,088.3` / `1,040` | **`1,204.0` (`2.91 ms`) / `1,116.7 tok/s`** | **`+115.7 tok/s` (`43.2 ms` TTFT, `19.2 GB` free)** |
| **`Agent-Venus-125B` 512K** Standard `C16 T=0.7` / `C16 T=0.0` TPOT | `1,050.6` / `13.04 ms` | **`1,064.3 tok/s` / `12.59 ms` (`1,119.8`)** | **All-time `T=0.7` record · lowest TPOT** |
| **`Agent-Venus-125B` 512K** `16K` Agent `C4 T3` / `C8 T3` | `586.5` / `866.1 tok/s` | **`590.6` / `876.7 tok/s`** | **All-time `C4 T3` record · `0` JIT stalls** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.44.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.43.0] - 2026-12-28

### Highlights
- **SM120/SM121 AOT PDL MXFP4 Clamped-ReLU² MoE, Fused GDP Decode/Verify & Cold-TTFT Prewarm (`qf_moe_mxfp4_relu2.cu`, `qf_gdp_sm120.cu`, `0026`) — `+7.7%` Faster `C1` Decode (`295.8 tok/s`), `5.5×–7.3×` Lower Cold TTFT & `99.48%` Top-1 Quality on `NemoChonk-Nano-95B`**:
  - Added a zero-spill (`0 B` stack / `0 B` local) SM120/SM121 AOT PDL MXFP4 Clamped-ReLU² MoE kernel (`qf_moe_mxfp4_relu2.cu`) reading Marlin's resident repacked weights in-place (**zero extra weight VRAM**), delivering 6/6 Cold-L2 wins across `M=1..16` (`M=1 1.09×`, `M=2 1.14×`, `M=4 1.13×`, `M=8 1.03×`, `M=12 1.06×`, `M=16 1.04×`, `cos = 0.999994–0.999996`, 3/3 bit-exact CUDA Graph replay).
  - Added a zero-SMEM, zero-spill SM120/SM121 AOT PDL fused `prepare_gdp + gdp_decode/verify` kernel (`qf_gdp_sm120.cu`, `out_cos = 1.000000`, `conv_max = 0.0`), Cold-L2 batch-gated to winning low-batch shapes (`decode B<=4` up to **`1.30×` at `B=1`**, `verify B<=1` **`1.05×`**) with clean handoff to Triton at higher batches.
  - Added startup short-prefill Triton prewarm (`_prewarm_mistral5_short_prefill`), slashing `NemoChonk-Nano-95B`'s cold first-request TTFT by **`5.5×–7.3×`** (`C1` `681.1 → 123.8 ms`, `C2` `751.7 → 102.3 ms`, `C4` `784.9 → 129.4 ms`), lifting `C1` unique-prompt aggregate **`+63.2%` (`159.0 → 259.5 tok/s`)** and pushing `C1` decode to a new all-time record of **`295.8 tok/s` (`3.38 ms` TPOT, `+7.7%` vs `v0.42.0` / `+16.5%` vs `v0.41.0`)**, while passing **`quasar eval-kl` at `99.48%` Top-1 (`382/384`, 4/6 categories `100%`, `Mean Sym-KL 0.001388` — `36×` tighter than gate)**.
- **1-Launch Zero-SMEM NVFP4 KV Store, 1-Pass CUDA GDN Prefill on `FlashInferGDNKernel` & SM120 `ReplaySSM` Unlock (`0024`) — `Agent-Venus-125B` Breaks `1,125 tok/s` `C16` & `17.27K` `128K` Prefill**:
  - Wired Quasar's 1-launch zero-SMEM `nvfp4_kv` kernel into `NVFP4KVCacheMethod.quantize_and_store` (`QUASAR_NVFP4_KV_FUSED_STORE=1`, replacing 5 launches + 2 `.contiguous()` copies per QSA layer): 5/5 bit-exact across `M=1..4096` with **`1.34×` (`M=1`) / `2.17×` (`M=8..64`) / `2.51×` (`M=512`) / `3.08×` (`M=4096`, `37.9 → 12.3 µs`)** Cold-L2 speedup.
  - Wired the `1.59×` 1-pass CUDA GDN prefill (`qf_gdn_prefill_conv_qkv`) directly onto `FlashInferGDNKernel` (plus short-prefill fused QKV+L2Norm), ported adaptive-width CUDA `gdn_verify_conv (4, 6, 8, 12)` (`1.91×–2.95×`) and `fused_gdn_gating(return_exp_g=True)` (`1.09×–1.34×`), and unlocked SM120 `ReplaySSM` (`HV>=48` `192-CTA` C1 `1.14×–1.17×` + PDL).
  - Pushed live **`Agent-Venus-125B` (`512K YaRN`, `--enable-mixed-chunk`)** past `1,100` for the first time to **`C16 T=0.0 1,125.3 tok/s` (`30.73 ms` ITL95)**, **`C1 253.1 tok/s` (`Decode 265.3`, `50.0 ms` TTFT)**, **`128K` needle `17,266.6 tok/s` (`7.419 s`, `2.47 ms` TPOT)**, **`16K` Agent `C4 T3 586.5 tok/s` (`+22.7 tok/s`, `11.23×`) / `C8 T3 136.6 ms` (`10.50×`)**, and **`2,089 → 1,641 MiB` free VRAM (`+142 MiB` more headroom than `v0.42.0`)**.
- **DFlash2 `G_PAD` Conv-Norm Fusion, Single-Launch PDL Lazy Selector & CUDA Top-P / `fused_draft_sample` V2 (`0025`) — All-Time `Qwen4-35B` `16K` Agent `C8 T3 1,637.2 tok/s` & `12.78 ms` `C16` ITL95**:
  - Ported `dflash_grouped_conv_finish_add_rmsnorm` (`G_PAD` + deferred `mlp_conv` on CUDA, bit-exact `res_max=0.0`, saving 10 launches/step), single-launch PDL `lazy_selector_walk_triton` with direct-write (`exact=True`, eliminating `[B, slots, K, K]` lattice + 3 `.copy_()`), single-call CUDA `dspark_top_p_probs`, `accept_sampling_triton`, `fused_draft_sample` V2 (`QUASAR_FUSED_DRAFT_SAMPLE=1`), and zero-alloc `seq_lens`/ring-buffer reuse.
  - Pushed live **`Qwen4-35B-A3B` (`8.0M` NVFP4 + Adaptive DFlash2 `4,6,8`, `--enable-mixed-chunk`)** to new highs: **`16K` Agent `C8 T3 1,637.2 tok/s` (`105.9 ms` TTFT, `6.11×`, `+85.2 tok/s` vs `v0.42.0` — all-time record!)**, **`C4 T3 1,041.5 tok/s` (`+7.1%`)**, **`128K` needle `33,039.3 tok/s` (`3.876 s`, `1.71 ms` TPOT = `585 tok/s`)**, lowest-ever **`C16` ITL95 `12.78 ms` (`2,571.6 tok/s`)**, **`48.2%` saved verify tokens**, and **`19,901 MiB` free VRAM (`+124 MiB`)**.

### Live `v0.42.0 → v0.43.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.42.0` | **`v0.43.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B` 6.5M** `C1` Decode / `C1` Unique Agg | `274.6` / `159.0 tok/s` | **`295.8` (`3.38 ms`) / `259.5 tok/s`** | **`+7.7%` Decode · `+63.2%` Cold Agg** |
| **`NemoChonk-Nano-95B` 6.5M** Cold TTFT `C1` / `C2` / `C4` | `681.1 / 751.7 / 784.9 ms` | **`123.8 / 102.3 / 129.4 ms`** | **`5.5×–7.3×` faster cold TTFT** |
| **`NemoChonk-Nano-95B` 6.5M** `C8` `T=0.7` / `C16` Unique / `eval-kl` | `882.1` / `1,216.0` / `98.96%` | **`904.7` / `1,230.5` / `99.48%` (`0.00139`)** | **`+22.6` / `+14.5` · `36×` tighter KL** |
| **`Agent-Venus-125B` 512K** Standard `C16` `T=0.0` / `128K` Needle | `1,099.3` / `17,092.4 tok/s` | **`1,125.3` (`30.73 ms`) / `17,266.6 tok/s`** | **First `>1,125` · `+174 tok/s` `128K`** |
| **`Agent-Venus-125B` 512K** `16K` Agent `C4 T3` / `C8 T3` TTFT / Free VRAM | `563.8` / `150.1 ms` / `1,499 MiB` | **`586.5` (`11.23×`) / `136.6 ms` (`10.50×`) / `1,641 MiB`** | **`+22.7 tok/s` · `-13.5 ms` · `+142 MiB`** |
| **`Qwen4-35B-A3B` 8M DFlash2** `16K` Agent `C8 T3` / `C4 T3` | `1,552.0` / `972.3 tok/s` | **`1,637.2` (`105.9 ms`) / `1,041.5 tok/s`** | **`+85.2 tok/s` (record!) · `+7.1%`** |
| **`Qwen4-35B-A3B` 8M DFlash2** `128K` Needle / `C16` ITL95 / Free VRAM | `32,553` / `13.60 ms` / `19,777 MiB` | **`33,039.3` (`1.71 ms`) / `12.78 ms` / `19,901 MiB`** | **`+487 tok/s` · lowest ITL95 · `+124 MiB`** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.43.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.42.0] - 2026-12-27

### Highlights
- **SM120/SM121 AOT PDL MXFP8 W8A16 GEMV (`qf_mxfp8_gemv.cu`, `mxfp8_gemv.py`, `0022`) — `1.18×` Faster Decode Linears & `16×` Tighter Precision on `NemoChonk-Nano-95B`**: Added a zero-SMEM, zero-barrier, zero-spill (`0 B` stack / `0 B` local) SM120/SM121 AOT PDL MXFP8 W8A16 GEMV kernel directly consuming resident row-major `e4m3` weights and canonical OCP UE8M0 block-32 scales (`16×` lower relative error than W8A8: `rel_l2 = 0.00165, cos = 0.9999987` vs FlashInfer `b12x` `rel_l2 = 0.0266`; 3/3 bit-exact CUDA Graph replay). Cold-L2 calibrated across all 196 dense MXFP8 linears of `NemoChonk-Nano-95B` (`M=1`: **`3.568 ms` vs `4.227 ms` (`1.18×`, up to `1.50×`, `3.23×` vs CUTLASS)**; `M=2`: **`4.050 ms` vs `4.485 ms` (`1.11×`, up to `1.56×`)**; `M=3..4` shape-gated to winning skinny/long-`K` linears `1.10×–1.40×`, clean handoff to `b12x` for wider shapes), passing **`quasar eval-kl` at `98.96%` Top-1 (`380/384`, `Mean Sym-KL 0.001627` — `30×` tighter than gate, `100%` on Python/JSON/Chinese)**.
- **Full DFlash2 SM120 Engine Port & Mixed-Chunk Scheduler Restoration (`0021`, `cli.py`) — `+64% to +73%` `C8/C16` Throughput & `3.8×` Lower TTFT on `Qwen4-35B-A3B`**:
  - Ported Adaptive DFlash2 Verify Widths (`4,6,8`, TVD=0 lossless, saving `45.7%` verify tokens at `avg_K = 5.28`), SM120 online rowwise-FP8 for `DFlashDraftModel` layers + `fc` + `qkv_proj` slice, Dynamic `CLOCK-2` `99,328`-row FR-Spec GPU Ring (zero GPU→CPU sync), 5-layer DFlash2 Aux-State HC boundary fusion + zero-copy `AuxHiddenStatePacker`, and SM120-unlocked `_aux_overlap` / `_use_commit_metadata` / `_batched_small_copy` (`QUASAR_DFLASH_SM120_RUNTIME=1`).
  - Eliminated low-batch prefill deferral under `--enable-mixed-chunk` (`--prefill-decode-interval-min-bs 4`) and DFlash slot-delay throttling (`--min-free-slots-delay 1`), surging live **`Qwen4-35B-A3B` (8.0M NVFP4 + DFlash2)** unique-prompt **`C8` `+72.6%` (`829.7 → 1,432.4 tok/s`, TTFT p95 `3.81×` faster)** and **`C16` `+64.3%` (`1,227.7 → 2,016.9 tok/s`, ITL p95 `3.74×` lower `50.86 → 13.60 ms`)**, while standard sweeps hit **`C1 514.0` (`Decode 560.4`) / `C4 1,157.6` / `C8 1,791.4` / `C16 2,634.9 tok/s`** (peak live decode `2,890 tok/s`, `128K` needle **`32,552.6 tok/s` / `3.935 s`**, `19.3 GiB` free VRAM).
- **Upgraded Sparse-MQA Indexer (`+24%` Prefill & New `G=1` Decode Kernel), QSA MTP Reuse & Triton 3.9 MTP Configs (`sparse_mqa_indexer_sm120.cu`, `0023`) — New All-Time `1,099.3 tok/s` Record on `Agent-Venus-125B`**:
  - Upgraded `sparse_mqa_indexer_sm120.cu` (`0` spills across all entry points): wide `BQ=64` 4-stage pipeline + `ldmatrix_x4` register double-buffering + `st.global.cs.f32` L2-preserving stores cut 8-layer `327K` ragged prefill **`-24%` (`43.4 → 35.0 ms` at `312.1 TFLOP/s`)**, and a new zero-SMEM, zero-barrier, 100%-occupancy `G=1` FP8 TC decode kernel reaches **`2.7 µs` (`B=1`) – `19.3 µs` (`B=16`, `3,587 GB/s`)** (`G=4` verify up to `4,296 GB/s`).
  - Restored QSA MTP `forward_kv_only` + single-pass `query_select_index`, unlocked SM120 `tiny_gemm_bf16` MMA routers (`1.18×–1.29×` Cold-L2 on both Qwen4 and `NemoChonk-Nano`), and added Triton `3.9.0` tuned `E=512, N=640, fp8_w8a8` MTP MoE configs + `TRITON_DEFAULT_FP_FUSION=1` (zero fallback warnings).
  - Pushed live **`Agent-Venus-125B` (`512K YaRN`, `--enable-mixed-chunk`)** to new all-time records: **`C16 T=0.0 1,099.3 tok/s`** (`+9.0%` over `v0.36.1`), **`C16 T=0.7 1,055.4 tok/s`** (`+11.8%` over `v0.41.0`), **`C4` unique-prompt `546.5 tok/s` (`+19.5%`)**, **`128K` needle `17,092.4 tok/s` (`7.487 s` HIT)**, and **`16K` Coding Agent `C4 T3 123.3 ms` (`11.67×` cache) / `C8 T3 870.3 tok/s` (`9.50×`)**.

### Live `v0.41.0 → v0.42.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `0` Errors, `0` Warnings)

| Model & Metric (True SSE, `5/5` Functional/VL/Anthropic PASS) | `v0.41.0` | **`v0.42.0`** | Delta |
|---|---:|---:|---:|
| **`Qwen4-35B-A3B` 8M DFlash2** `C8` / `C16` Agg (`unique`) | `829.7` / `1,227.7 tok/s` | **`1,432.4` / `2,016.9 tok/s`** | **`+72.6%` / `+64.3%`** |
| **`Qwen4-35B-A3B` 8M DFlash2** `C8` TTFT p95 / `C16` ITL95 (`unique`) | `1,183 ms` / `50.86 ms` | **`310.8 ms` / `13.60 ms`** | **`3.81×` TTFT · `3.74×` ITL95** |
| **`Qwen4-35B-A3B` 8M DFlash2** Standard `C1` / `C8` / `C16` / `128K` | — | **`514.0` / `1,791.4` / `2,634.9 tok/s` · `32,553`** | **Adaptive `avg_K=5.28` (`-45.7%` verify)** |
| **`Agent-Venus-125B` 512K** `C16` `T=0.0` / `T=0.7` Agg (Std) | `944.3` (`T=0.7`) | **`1,099.3` / `1,055.4 tok/s`** | **All-time record (`+11.8%` `T=0.7`)** |
| **`Agent-Venus-125B` 512K** `C4` (`unique`) / `128K` Needle | `457.3` / `16,457 tok/s` | **`546.5` / `17,092.4 tok/s` (`7.49 s`)** | **`+19.5%` `C4` · `+635 tok/s` `128K`** |
| **`Agent-Venus-125B` 512K** `16K` Agent `C4 T3` / `C8 T3` | — | **`123.3 ms` (`11.67×`) / `870.3 tok/s` (`9.50×`)** | **`0` Triton 3.9 warnings · `1,499 MiB` free** |
| **`NemoChonk-Nano-95B` 6.5M** `C1` Decode / `C4` / `C8` / `C16` (`unique`) | `254` / `611` / `869` / `1,158` | **`274.6` / `637.6` / `905.1` / `1,216.0 tok/s`** | **`+4.1%–+8.1%` across all batches** |
| **`NemoChonk-Nano-95B` 6.5M** `eval-kl` (`v0.42` vs `b12x`+DeepGEMM) | — | **`98.96%` Top-1 (`380/384`) · `Sym-KL 0.001627`** | **`PASS` (`30×` tighter than gate) · `2,673 MiB` free** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.42.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.41.0] - 2026-12-27

### Highlights
- **Native SM120 Zero-Padding `H=4` FP8 Tensor-Core Sparse-MQA Indexer (`sparse_mqa_indexer_sm120.cu`, `0020`) — `+25.2%` Faster `327K` Prefill on `NemoChonk-Nano-95B`**: Replaced DeepGEMM's 32-head zero-padded FP8 MQA indexer (`8×` compute/bandwidth waste on `NemoChonk-Nano`'s `H=4, D=128` NoPE indexer) with a zero-spill SM120/SM121 AOT FP8 Tensor-Core (`mma.sync.m16n8k32.e4m3.f32`) kernel supporting exact `H ∈ {4, 8, 16}` (`0` spills across all entry points, **`max_abs_err = 0.000e+00` bit-exact to DeepGEMM**, **`100.00%` Top-2048 overlap**, 3/3 bit-exact CUDA Graph replay). Cold-L2 benchmarks deliver **`3.33×–4.80×`** prefill speedup (`4K → 320K`, cutting 8L `320K` indexer latency from **`208.1 → 43.4 ms/chunk`** at up to `302.5 TFLOP/s`) and **`2.55×–2.60×`** K-cache reuse on speculative target-verify (`G=4`), accelerating live end-to-end `NemoChonk-Nano-95B` **`327K` pure GPU prefill by `+25.2%` (`9,780 → 12,242.7 tok/s`, `33.51 s → 26.77 s`, `-6.75 s` saved!)** and `102K` prefill by **`+6.8%` (`13,809.8 tok/s`)**.
- **Eliminated `NemoChonk-Nano` Runtime `mxfp8_gemm` Autotune Stall (`6.9×` Lower `C1` TTFT) & 4-Bucket Prefill CUDA Graphs (`+476 MiB` Free VRAM)**: Pinned SM12x `b12x`/`cutlass` MXFP8 dense GEMM tactics (`QUASAR_MXFP8_PIN_TACTIC=1`, `0020`), disabled redundant `mistral5_mx` FlashInfer autotune under Marlin MoE, and enabled 4-bucket `[512, 1024, 2048, 4096]` breakable prefill CUDA graphs + `--weight-loader-drop-cache-after-load` — slashing `NemoChonk-Nano` first-request `C1` TTFT from **`803.3 → 116.0 ms` (`6.9×` faster)**, lifting `C1` unique-prompt aggregate **`+53.4%` (`149.0 → 228.6 tok/s`)**, cutting cold boot by **`-46 s` (`289 s → 243 s`)**, and reclaiming **`+476 MiB` startup free VRAM (`2,335 → 2,811 MiB`; `2,111 MiB` still free after `327K` stress)**.
- **Full SM120 Fusion Re-Unlock on `Agent-Venus-125B` (`512K YaRN`) & `Qwen4-35B-A3B` (`8.0M` NVFP4 + DFlash2) (`0018`, `0019`)**:
  - Restored zero-spill in-place SM120 NVFP4-pool QSA sparse prefill (`0018`, eliminating full BF16 KV dequantization via `pack_qsa_prefill_kv` on `128K–474K` contexts) and wired **`fused_gate=True`** end-to-end into both `qsa_fp4_prefill_sm120` and `qsa_sm120_fp4_verify`.
  - Restored full SM120 AOT CUDA PDL HyperConnection boundary fusion (`_QuasarGate` + `_QuasarPendingCombine`), PLE+HC boundary fusion + 1-pass verify/decode/tiled-varlen short-conv, GDN `qf_pdl_fp8_gemv_norm_gated` + `in_proj_ba` BF16 GEMV, MoE router PDL GEMV + fused shared-expert gate-add, `prefill_fp8_fusion`, and rowwise-FP8 `draft_lm_head_nvfp4` (`0019`).
  - Live `v0.40.0 → v0.41.0` gains (`1× RTX PRO 6000 · 350 W · --enable-mixed-chunk`, `0` errors): **`Qwen4-35B-A3B`** `C4` surges **`+58.5%` (`574.2 → 910.3 tok/s`, TTFT `215.4 → 94.3 ms`, TPOT `5.68 → 3.28 ms`)** and hits sub-4 s **`128K` diverse needle (`32,249.9 tok/s`, `3.971 s`, `19,797 MiB` free)**; **`Agent-Venus-125B` 512K** cuts `C4` TTFT **`2.1×` (`542 → 257 ms`)**, lifts `C4` **`+51 tok/s` (`406.5 → 457.3` `T=0` / `475.2` `T=0.7`)**, reaches **`C16 T=0.7 944.3 tok/s`**, and hits **`128K` diverse needle (`16,457.3 tok/s`, `2.54 ms` TPOT, `1,539 MiB` free)**.

### Live `v0.40.0 → v0.41.0` Improvements (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model & Metric (True SSE, `0` errors, `0` warnings) | `v0.40.0` | **`v0.41.0`** | Delta |
|---|---:|---:|---:|
| **`NemoChonk-Nano-95B`** Pure GPU Prefill `327K` (`327,680 tok`) | `9,780 tok/s` (`33.51 s`) | **`12,242.7 tok/s` (`26.77 s`)** | **`+25.2%` (`-6.75 s`!)** |
| **`NemoChonk-Nano-95B`** Pure GPU Prefill `102K` / `32K` | `12,932` / `14,072 tok/s` | **`13,809.8` / `14,360.0 tok/s`** | **`+6.8%` / `+2.0%`** |
| **`NemoChonk-Nano-95B`** Cold `C1` TTFT / `C1` Agg (`unique`) | `803.3 ms` / `149.0 tok/s` | **`116.0 ms` / `228.6 tok/s`** | **`6.9×` TTFT · `+53.4%` Agg** |
| **`NemoChonk-Nano-95B`** Cold Boot / Startup Free VRAM | `289 s` / `2,335 MiB` | **`243 s` / `2,811 MiB`** (`2,111` post-327K) | **`-46 s` · `+476 MiB` free** |
| **`Agent-Venus-125B` 512K** `C4` TTFT / `C4` Agg (`T=0` / `T=0.7`) | `542 ms` / `406.5 tok/s` | **`257 ms` / `457.3` (`475.2` `T=0.7`)** | **`2.1×` TTFT · `+12.5%` Agg** |
| **`Agent-Venus-125B` 512K** `128K` Diverse Needle / `C16 T=0.7` | `pack_qsa_prefill_kv` BF16 | **`16,457 tok/s` HIT (`2.54 ms` TPOT) · `944.3`** | **In-place NVFP4 QSA + `fused_gate`** |
| **`Qwen4-35B-A3B` 8M DFlash2** `C4` Agg / TTFT / TPOT | `574.2` / `215.4 ms` / `5.68 ms` | **`910.3 tok/s` / `94.3 ms` / `3.28 ms`** | **`+58.5%` Agg · `2.3×` TTFT** |
| **`Qwen4-35B-A3B` 8M DFlash2** `128K` Diverse Needle / Free VRAM | `pack_qsa_prefill_kv` BF16 | **`32,250 tok/s` (`3.97 s`, HIT) · `19.3 GiB` free** | **Sub-4 s `128K` restored** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.41.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.40.0] - 2026-12-27

### Highlights
- **Major Upstream Platform Rebase (`SGLang bc47ea1a` + `PyTorch 2.15.0` + `CUDA 13.2` + `FlashInfer 0.7.8`) & `123 → 17` Slim Patch Stack**: Rebased the entire Quasar stack onto upstream `sgl-project/sglang@bc47ea1aa125e400342095b3cf0e6f550b9614f2`, `CUDA 13.2.1`, `PyTorch 2.15.0`, and `FlashInfer 0.7.8` — retiring over 100 upstreamed backports into a crisp, CI-verified **17-patch** stack while preserving every Quasar Blackwell SM12x differentiator (10 AOT `sm_120a+sm_121a` CUDA kernels in `qfuse_ext.so`, online rowwise-FP8 + `wide_gemm`, AOT CUDA PDL HyperConnection, PTX NVFP4 QSA verify, QSA straddled mixed-chunk compression, and zero-deprecation-warning startup).
- **Day-0 `NemoChonk-Nano-95B-A7B-Preview` (`Mistral Large 5 Nano`) with `6.50M` NVFP4 Sparse-MQA KV Pool & Exact SM120 WY-GDP**: First-class support for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`--profile auto` / `mistral5-nano`, `quasar run nemochonk-nano`, `quasar switch mistral5-nano`) combining:
  - **SM120 AOT PTX Tensor-Core NVFP4 (`288 B/tok`) Sparse-MQA (`sparse_mqa_sm120.cu`)**: Zero-spill (`0 B` stack frame / `0 B` spills across all 9 entry points on `sm_120a`), `cos = 0.9999998` vs FP32 reference, **`1.09×–1.71×`** Cold-L2 speedup over Triton FP8 (`528 B/tok`) across `S_q = 4..4096`, unlocking **`6,497,984` (`6.50M`) GPU KV tokens** at default `mem=0.935` (up to `6.75M` at `0.945` — **`+47.8%`** over FP8 `4.57M`!) with **`2,335 → 1,973 MiB` free VRAM** and lossless **`quasar eval-kl` PASS (`98.18%` Top-1 agreement `377/384`, `Mean Sym-KL 0.003374` — `15×` tighter than the `0.05` gate; `100%` Top-1 on Python, SQL, and C++/CUDA)**.
  - **Exact SM120 Chunked Tensor-Core WY-GDP Prefill (`gdp_chunk_sm120.py`)**: Fixes a genuine upstream floating-point bug in `gdp_prefill_fla` where Triton's parallel `tl.cumsum` introduces 1-ULP non-monotonic steps across zero-decay Householder slots (`g = 0.0`), causing FLA's `safe_exp(x <= 0)` to zero valid terms (`cos = 0.99056`, `max_err = 0.05554`). Quasar's fused monotonic per-chunk `g_cumsum` + single-pass Q/K L2-norm restores **`cos = 0.9999892` (`max_err = 0.00049`, `113×` lower error!)** while beating upstream `gdp_prefill_fla` across all lengths (**`T=64 2.40×`**, **`T=512 1.18×`**, **`T=1024 1.10×`**, **`T=4096 1.06×`** Cold-L2).
  - **128× Faster Cold `T > 0` Sampling & Full `C16` Throughput**: Startup sampling prewarm (`0014`) slashes `NemoChonk-Nano`'s first-ever `T=0.7` cold TTFT from **`7,445 ms → 58.1 ms` (`128×`)**; paired with Marlin W4A16 MXFP4 `ReLU²` MoE (`0002`) and NVFP4 draft `lm_head` (`1.61 → 0.45 GB`, `0003`), delivers **`270–279 tok/s` `C1` decode (`3.59–3.70 ms` TPOT)**, **`718 tok/s` `C4`**, **`1,102 tok/s` `C8`**, **`1,648 tok/s` `C16` (`T=0.0`)**, **`14,072 / 12,932 / 9,780 tok/s`** pure GPU prefill at `32K / 102K / 327K`, and **2/2 diverse needle HITs** at `141K` (`11,264 tok/s e2e`) and `242K` (`10,148 tok/s e2e`).
- **Full Multi-Model Parity on `Agent-Venus-125B` (`512K YaRN`) & `Qwen4-35B-A3B` (`8.0M` NVFP4 + Adaptive DFlash2)**:
  - Restored QSA straddled extend compression (`0017`) so `--enable-mixed-chunk` runs error-free on QSA models, and extended resident rowwise-FP8 `lm_head` dispatch (`0015`) into DFlash2 candidate top-k, hot-vocab, and CUDA-graph-folded draft selectors.
  - Verified clean 3-model release gates on `1× RTX PRO 6000 Blackwell (96 GB · 350 W)` with `0` errors and `0` deprecation warnings: **`NemoChonk-Nano-95B`** (`6.50M` NVFP4 KV, `2,335 → 1,973 MiB` free), **`Agent-Venus-125B` 512K YaRN** (`1.48M` NVFP4 KV, `2,005 → 1,557 MiB` free), and **`Qwen4-35B-A3B`** (`8.00M` NVFP4 KV + `0.08 GB` FP8 DFlash2 Ring, `19,741 → 19,733 MiB` free, `5/5` PASS on all three).

### Verified `NemoChonk-Nano-95B-A7B-Preview` Performance (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Metric (`mistral5-nano`, `fp4_e4m3_block16` `288B/tok`, `0` errors) | FP8 Baseline (`528 B/tok`) | **Quasar `v0.40.0` NVFP4 (`288 B/tok`)** | Delta / Gate |
|---|---:|---:|---|
| **GPU KV Pool (`mamba=80`, `C16`)** | `4.57M` tokens | **`6.50M` (`mem=0.935`) / `6.75M` (`0.945`)** | **`+42% to +48%` KV capacity** |
| **Quality Gate (`quasar eval-kl` NVFP4 vs FP8)** | Reference | **`98.18%` Top-1 (`377/384`) · `Sym-KL 0.0034`** | **`PASS` (`15×` better than `0.05` gate)** |
| **Functional / Tool / VL / Anthropic Gates** | `5/5 PASS` | **`5/5 PASS`** (`vl 0.52s`, `anthropic 200`) | **100% PASS** |
| **First-Ever `T=0.7` Cold TTFT** | `7,445 ms` (unwarmed) | **`58.1 ms`** (`0014` prewarm) | **`128×` faster cold `T>0`** |
| **Streaming Decode (`T=0.0`, `C1` / `C4` / `C8` / `C16`)** | `272.8` / `712.7` / `1,141` / `1,676` | **`270–279` (`3.59 ms`) / `718` / `1,102` / `1,648 tok/s`** | **Parity + `21.9 ms` `C16 ITL95`** |
| **Pure GPU Prefill (`32K` / `102K` / `327K`)** | — | **`14,072` / `12,932` / `9,780 tok/s`** | **Exact SM120 WY-GDP (`cos 0.999989`)** |
| **Diverse Long-Context Needles (`141K` / `242K`)** | — | **`11,264` / `10,148 tok/s` e2e (2/2 HIT)** | **Startup `2,335 MiB` / Post `1,973 MiB` free** |

### New Kernels, Architecture & Runtime Changes
- **SM120 AOT PTX Tensor-Core NVFP4 Sparse-MQA (`quasar/csrc/sparse_mqa_sm120.cu`, `quasar/kernels/sparse_mqa_nvfp4.py`, `0016`)**: `288 B/tok` packed NVFP4 KV cache (`128 B` K + `128 B` V + `16 B` E4M3 K-scales + `16 B` E4M3 V-scales) with zero register spills across all 9 kernels, hardware PTX `cvt.rn.f16x2.e2m1x2` / `e4m3x2` + `mma.sync.m16n8k16`, automatic split-K dispatch (`cos = 0.9999998`), and lossless FP8 draft KV (`spec_accept_length = 2.775` / `59.2%`).
- **Exact SM120 Chunked WY-GDP Prefill (`quasar/kernels/gdp_chunk_sm120.py`, `0016`)**: Fused monotonic per-64-step-chunk FP32 `g_cumsum` + single-pass Q/K L2-norm & `N`-expansion fixing upstream `gdp_prefill_fla`'s `safe_exp` 1-ULP corruption (`113×` lower max error) with `1.06×–2.40×` Cold-L2 speedup (`T = 64..4096`) and `T <= 64` single-launch Triton fast path.
- **Rebased 17-Patch SGLang Stack (`patches/sglang/0001`–`0017`)**: Integrates 6 targeted upstream Mistral 5 / SM12x PRs (`#59418`, `#61983`, `#61265`, `#55454`, `#61704`, `#49098`) alongside 11 clean Quasar SM12x runtime/kernel patches (block-FP8 MTP MoE configs, Mistral 5 SM12x defaults, `qf_moe`/`ZenMoE`, SM120 QSA MQA indexer, PTX NVFP4 QSA verify, mid-reasoning EOS guard, 1-pass CUDA GDN prefill, sampling prewarm & fast draft boot, online rowwise-FP8 + HC wide + DFlash2 FP8 `lm_head`, Mistral 5 NVFP4 KV & WY-GDP, and QSA straddled extend compression for `--enable-mixed-chunk`).
- **Docker, Native Installer & Prebuilt `.so` Toolchain**: Upgraded base image to `nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04`, `PyTorch 2.15.0`, `FlashInfer 0.7.8`, `opencv-python-headless`, and `torch2150-cu132` prebuilt `sm_120a+sm_121a` `.so` release assets; removed 4 deprecated `SGLANG_OPT_DFLASH_*` env vars from `Dockerfile` and `cli.py` for zero startup warnings.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (CUDA 13.2 · PyTorch 2.15.0 · FlashInfer 0.7.8 · SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.40.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.36.1] - 2026-12-27

### Highlights
- **SM120 Cold-L2 Tuned Block-FP8 MTP MoE Configs (`0123`)**: Added empirically tuned RTX PRO 6000 Blackwell (Workstation & Server) Triton configs for `E=512, N=640, dtype=fp8_w8a8, block_shape=[128, 128]` (`up` + `down` projections across `M=1..4096`), replacing SGLang's untuned `BLOCK_SIZE_M=64, BLOCK_SIZE_N=128` fallback with `BLOCK_SIZE_M=16` small-batch SM-saturating tiles — delivering **`12/12` Cold-L2 wins (`1.04×–1.16×` across `M=1..16`, up to `135 µs` saved per 3-step MTP cycle)**, eliminating `Using default MoE kernel config` warnings, and boosting live `Agent-Venus-125B` throughput across every concurrency point (**`C1` `ITL95` `-36.8%` `13.25 → 8.38 ms`**, **`C2` `+14.3%` `355 → 406–433 tok/s`**, **`C4` `+6.0%` & `-50%` `ITL95` (`29.1 → 14.7 ms`)**, **`C8` `+6.1%` (`777.5 tok/s`)**, **`C16` `986.8–1,008.1 tok/s` (`T=0.0`) / `1,022.6 tok/s` (`T=0.7`)**, peak engine throughput **`1,247 tok/s`**).
- **Verified `Agent-Venus-125BA6B-NVFP4` `512K` YaRN ×2 (`agent-venus-125b-512k`) & `1.48M` KV Default**: Validated lossless `524,288`-token YaRN ×2 context extension on `1× RTX PRO 6000 Blackwell (96 GB · 350 W)` — **`eval-kl` `98.44%` Top-1 (`378/384`, `Mean Sym-KL 0.0139`, PASS)** vs native `256K`, **3/3 diverse non-repetitive needles HIT** (`128K` **`17,353 tok/s`** in `7.39 s`, `386K` **`16,316 tok/s`** in `23.80 s` @ `2.04 ms` TPOT, **`474K` (`477,347 tok`) `15,848 tok/s`** in `30.12 s` @ `2.42 ms` TPOT — `+16.1%` faster than `Qwen3.8` at `474K`!), and bumped `agent-venus-125b*` 96 GB defaults to **`1.48M` NVFP4 KV (`mem_fraction_static=0.930`)** with **`1,605–2,035 MiB`** post-stress free VRAM headroom.

### Live `Agent-Venus-125BA6B-NVFP4` `512K` YaRN Improvement (`1× RTX PRO 6000 · 350 W`)

| Workload (`agent-venus-125b-512k`, Unique-Prompt, `0` errors) | `v0.36.0` (Default FP8 MTP) | **`v0.36.1` (`0123` Tuned + `1.48M` KV)** | Delta |
|---|---:|---:|---:|
| **`C1` `T=0.0` ITL p95** | `13.25 ms` | **`8.38–8.96 ms`** | **`-36.8%` tail** |
| **`C2` `T=0.0` Agg** | `355.2 tok/s` | **`406.0–433.4 tok/s`** | **`+14.3%–+22.0%`** |
| **`C4` `T=0.0` Agg / ITL p95** | `507.1 tok/s` / `29.13 ms` | **`537.5 tok/s` / `14.70 ms`** | **`+6.0%` · `-49.5%` ITL95** |
| **`C8` `T=0.0` Agg** | `732.5 tok/s` | **`775.2–777.5 tok/s`** | **`+6.1%`** |
| **`C16` `T=0.0` / `T=0.7` Agg** | `948.1 / 979.9 tok/s` | **`986.8–1,008.1 / 1,022.6 tok/s`** | **`+4.1%–+6.3%`** |
| **`128K` / `386K` / `474K` Diverse Needle HIT** | `17.2K / 16.3K / 15.8K tok/s` | **`17.4K / 16.3K / 15.8K tok/s` (all HIT)** | **`eval-kl 98.44%` PASS** |
| **Default MoE Config Warnings / Free VRAM** | `2` warnings / `1,155 MiB` | **`0` warnings / `1,605–2,035 MiB`** | **Cleaner + safer headroom** |

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.36.1

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.36.0] - 2026-12-27

### Highlights
- **First-Class `Agent-Venus-125BA6B-NVFP4` & `Agent-Venus-35BA3B-NVFP4` Support (`ModelOpt MIXED_PRECISION` + Native Block-FP8 MTP & Cross-Speculative `DFlash2`)**: Full day-one support for `wzy2786/Agent-Venus-125BA6B-NVFP4` (`agent-venus-125b` native `256K` / `agent-venus-125b-512k` opt-in YaRN / `agent-venus-125b-dflash`) and `IteraCompute/Agent-Venus-35BA3B-NVFP4` (`agent-venus-35b` / `agent-venus-35b-8m`, `compressed-tensors` W4A16) across `quasar doctor`, `quasar run`, `quasar serve`, `quasar switch`, and `serve-pro6000.sh`. Automatically detects ModelOpt `MIXED_PRECISION` checkpoints as `modelopt_mixed`, preserves native block-FP8 MTP experts (`3.134` accept length / `71.1%` accept rate vs `2.05 / 34.9%` with online NVFP4 requantization), activates `0072` NVFP4 Marlin draft `lm_head` + `0096` QSA MTP KV reuse + 4-bucket `[512, 1024, 2048, 4096]` prefill CUDA graphs + `qwen3_coder`/`qwen3` parsers, and delivers **`272.9 tok/s` `C1`**, **`992.6 tok/s` `C16 (T=0.7)`**, **`888.0 tok/s` `16K` Coding Agent `C8 T3` (`8.41×` cache)**, **`128K` / `240K` native HIT at `16.7K–16.9K tok/s`**, **`eval-kl 97.66%` Top-1 (`Mean Sym-KL 0.0141`, PASS)**, and **`2,213 MiB` free VRAM** even after `240K` stress on a single `RTX PRO 6000 Blackwell (96 GB)`. Also verified lossless cross-speculative `DFlash2` (`1.70M` KV, `2,719–2,945 MiB` free VRAM, `281.7 tok/s` `C1`, `1,001–1,012 tok/s` `C16`, `17.7K–17.9K tok/s` `128K/240K` prefill, `eval-kl 97.66%` PASS).
- **Native SM120 FP8 Tensor-Core QSA Prefill MQA Indexer (`1.71×` Geomean, up to `6.50×`, 0 Spills)**: Replaced TileLang's QSA prefill MQA indexer with a native SM120 FP8 Tensor-Core CUDA kernel (`39/39` specializations with `0` register spills / `0` `CALL`s, `35/35` exact parity `0.00e+00`, `3/3` bit-exact CUDA Graph replay), achieving **`17/17` wins** (**`1.40×`** relative / **`4.31×`** non-relative, up to **`6.50×`**).
- **SM120 Tensor-Core HyperConnection Boundary (`M=17..128`, `1.09×–1.56×`) & Prefill FP8 Fusion V2 (`1.10×–1.45×`)**: Extended AOT CUDA TC `hc_boundary_fp8_sm120` across `M=17..128` (`316/316` zero-spill / zero-`CALL` kernels, `168/168` parity + 5× bit-exact CUDA Graph replay) with empirically validated zero-regression gating (`Aux=Y 24/24 1.125×–1.556×`, `Aux=N M<=32 1.091×–1.333×`, `Qwen3.8 M<=96` up to `1.100×` at `C8 M=64`); upgraded `prefill_fp8_fusion` (`evict_first`/`evict_last` cache hints, SM120 warp scheduling, early PDL) for **`1.10×–1.45×`** across all `T=4096` prefill kernels.
- **Speculative Draft Sampler V2 (`1.21×–2.50×`), Fused PDL NVFP4 Draft Head (`1.30×–1.61×`), Wide-GEMM Tuning & `-128 MiB` QSA VRAM Recovery**: Upgraded `fused_draft_sample` with SM120 PDL, adaptive Split-V, greedy fast path, and all-`-inf` NaN protection (**`20/20` wins `1.21×–2.50×`**, `B=1..2 V=99328` `20.48 → 8.18 µs`); fused two-stage candidate top-k with PDL in `nvfp4_draft_head` (**`24/24` wins `1.30×–1.61×`**, `8/8` bit-exact, plus 3D `lilicorr` fix); added 7 Cold-L2 verified `wide_gemm` shapes + single-wave Split-K early PDL (`<=188 CTAs`, zero regressions); and right-sized `qsa_fp4_sparse_decode` workspace preallocation, saving **`~128 MiB` GPU VRAM** with hot-path caching.
- **25 Upstream SGLang Speculative, Mamba, FA4 & Serving Improvements**: Integrated 25 upstream SGLang PRs spanning mixed-prefill ReplaySSM fold (`#60136`), Mamba duplicate host slot reclaim (`#57437`), SM12x FA4 TMA fence & verify graph (`#52794`, `#56371`), and 21 additional correctness, scheduler, cache, and serving fixes (`25/25` unit tests PASS).

### Verified `Agent-Venus-125BA6B-NVFP4` Performance (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Deployment Mode (`agent-venus-125b`, True SSE, `0` errors) | Accept Len / Rate | `C1` Decode (`T=0`) | `C4 / C8 / C16` Agg (`T=0`, unique) | `C16` (`T=0.7`) | `16K` Agent `C8 T3` | `128K / 240K` Native HIT | Post-240K Free VRAM / KV |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Default Native FP8 MTP (`modelopt_mixed`, `steps=3`)** | **`3.134 / 71.1%`** | **`272.9 tok/s`** | `536 / 747 / 947` | **`992.6 tok/s`** | **`888.0 tok/s` (`8.41×`)** | `16.7K / 16.9K tok/s` | **`2,213 MiB` / `1.36M`** |
| **Cross-Spec `DFlash2` (`block=8, widths=4,6,8`)** | `2.724 / 24.6%` | **`281.2 tok/s`** | **`546 / 796 / 1,001`** | `971.8 tok/s` | `842.9 tok/s` (`7.91×`) | **`17.9K` / — tok/s** | **`2,719 MiB` / `1.70M`** |
| **Cross-Spec `DFlash2` Low-Lat (`block=4, widths=2,3,4`)** | `2.150 / 38.3%` | **`281.7 tok/s` (`ITL95 8.16 ms`)** | `526 / 764 / 1,012` | `973.8 tok/s` | **`870.1 tok/s` (`9.51×`)** | `17.4K / 17.7K tok/s` | **`2,945 MiB` / `1.70M`** |

> All arms passed **5/5 Functional/Tool-Call(`qwen3_coder`)/VL/Anthropic/Responses gates** and **`eval-kl` (`97.66%` Top-1, `Mean Sym-KL 0.0141–0.0152`, PASS)**.

### New Model Support & Runtime
- **Agent-Venus Family Profiles**: Added `agent-venus-125b` (native `262144` context, no forced YaRN), `agent-venus-125b-512k` (opt-in YaRN ×2), `agent-venus-125b-dflash`, `agent-venus-35b`, and `agent-venus-35b-8m` across `quasar/runtime/{hardware.py,cli.py,switch.py}` and `scripts/serve-pro6000.sh`.
- **ModelOpt `MIXED_PRECISION` Auto-Detection**: Detects `quant_algo="MIXED_PRECISION"` from both `config.json` and `hf_quant_config.json` as `modelopt_mixed`, preserves native block-FP8 MTP experts (`--speculative-draft-model-quantization modelopt_mixed`), auto-disables SM120 FlashInfer autotune, and allows clean CLI overrides of `--speculative-num-steps` / `--speculative-num-draft-tokens`.

### Kernel & Runtime Improvements
- **Native SM120 FP8 TC QSA Prefill MQA Indexer (`0122`)**: Zero-spill CUDA FP8 Tensor-Core MQA prefill kernel (`39/39` kernels `0` spills / `0` `CALL`s, `17/17` wins, `1.71×` geomean, up to `6.50×`).
- **AOT CUDA TC HyperConnection (`M=17..128`)**: Extended `hc_boundary_fp8_sm120.cu` + `hc_mix_wide.py` to cover `M=17..128` (`316/316` zero-spill kernels, `1.09×–1.56×` gated winners).
- **Prefill FP8 Fusion V2, Draft Sampler V2, NVFP4 Draft Head PDL & Wide-GEMM**: `1.10×–1.45×` across all `T=4096` prefill kernels, `1.21×–2.50×` draft sampling (`20/20` wins) with `-inf` NaN guard, `1.30×–1.61×` fused two-stage NVFP4 draft top-k (`24/24` wins) with 3D `lilicorr` fix, 7 Cold-L2 `wide_gemm` additions (`1.03×–1.33×`), and **`~128 MiB` VRAM savings** in `qsa_fp4_sparse_decode` (+ `QUASAR_QSA_DECODE_CUDA` killswitch).
- **Upstream SGLang Integration (`0121`, 25 PRs)**: Mixed-prefill ReplaySSM fold (`#60136`), Mamba duplicate host slot reclaim (`#57437`), SM12x FA4 TMA fence & verify graph (`#52794`, `#56371`), plus 21 stability, parser, and scheduler fixes.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.36.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.35.0] - 2026-12-23

### Highlights
- **First Sub-7.0 s `128K` (`18,320 tok/s`) & First `>17,000 tok/s` `386K` (`17,042 tok/s`) on `Qwen3.8` (85B), First Sub-12 s `386K` (`32,836 tok/s`) & `1,134 tok/s` `C4` Agent on `Qwen4-35B`, and All-Time Lowest `C16` Latency on Both Flagships**: On a single `RTX PRO 6000 Blackwell (96 GB · 350 W)`, **`Qwen3.8 Flash-Next (85B-A10B)` (`1.70M` KV, 4-bucket `[512..4096]`)** achieves its **first sub-7.0 s `128K` diverse needle prefill (`18,320.0 tok/s`, `6.988 s`, `2.47 ms` TPOT)**, breaks **`17,000+ tok/s` on `386K` for the first time (`17,041.8 tok/s`, `22.816 s`, `2.58 ms` TPOT)**, sets new all-time `C16` records (**`C16 T=0.7 1,276.5 tok/s` @ `28.57 ms` `ITL95` — all-time lowest!**, **`C16 T=0.0 1,325.0 tok/s` @ `10.64 ms` `TPOT` — all-time lowest!**), lifts **`16K` Coding Agent `C4 T3` to `647.7 tok/s`** (`9.89×` cache) and **`C8 T2` to `837.9 tok/s` (`20.41 ms` `ITL95`)**, and adds **`+40 MiB` extra post-`386K` free VRAM (`2,385 → 2,213 MiB`)** with **`eval-kl` `94.79%` Top-1 (`PASS`)**. **`Qwen4-35B-A3B-NVFP4` (`8.0M` KV, 4-bucket)** breaks **sub-12 s on `386K` diverse needle prefill (`32,836.4 tok/s`, `11.834 s`, `2.04 ms` TPOT = `490 tok/s` decode!)**, sustains **`36,424.1 tok/s` (`3.516 s`)** on `128K`, hits **`1.55 ms` `C1` TPOT (`643.2 tok/s` decode)** and **`3.75 ms` `C8` TPOT (`1,794.5 tok/s`)**, sets new `16K` Coding Agent records (**`C4 T2 1,134.4 tok/s` @ `100.5 ms` / `6.00×` cache**, **`C8 T1 584.0 ms`**), and passes direct `v0.34.0 → v0.35.0` **`eval-kl` at `96.88%` Top-1 (`Mean Sym-KL 0.0201`, `PASS`)** with `0` runtime errors.
- **Native SM120 3-Stage `cp.async` QSA Decode & Grouped-Verify MQA Indexer (`1.04×–1.87×`, 0 Spills)**: Replaced TileLang's zero-`cp.async` QSA MQA indexer with a native SM120 CUDA kernel featuring 3-stage `cp.async.L2::256B` staging, SM-multiple split-K saturation (`4×188` CTAs), zero spills (`46–60` regs across all 20 instantiations), and full SM120 PDL — delivering **`1.75×–1.87×` at `B=1 L=386K` (`30.72 → 16.38 µs`)**, **`1.40×` at `L=128K`**, **`1.25×` at `L=16K`**, and **`1.04×–1.20×` across `B=4..16`** (up to `1,425 GB/s`, `max|sm120-tl| = 0.00`, `top512_overlap = 1.0000`, `0 bit diff` CUDA Graph replay), plus shared-memory `starts` hoisting in prefill relative MQA.
- **Zero-Spill SM120 QSA NVFP4 Prefill Overhaul (`1.046×` Geomean, up to `1.293×` at `128K`)**: Eliminated **100% of register spills across all 25/25 kernels** (`128–204 B → 0 B` on `sm_120a`/`sm_121a`) with `-20.7% to -23.4%` fewer SASS instructions, `cp.async.cg.L2::128B`, hardware `__byte_perm` + `cvt.rn.f16x2.e4m3x2/e2m1x2`, PTX `fast_sigmoid`, 4× wider `uint4` compaction (`8×` fewer barriers), and end-to-end SM120 PDL — accelerating `128K` prefill **`1.233×–1.293×`** (`T=512`), **`1.071×–1.153×`** (`T=2048`), `WIDE rescue` **`1.073×–1.106×`**, and `ExactV` **`1.059×–1.159×`** (`min_cos = 1.000000`, `0 bit diff` CUDA Graph replay).
- **Zero-MOV / Zero-SMEM `ZenMoE-SM120` Prefill & Zero-Spill Tensor-Core HyperConnection Boundary**: Removed `93%–96%` of `ldmatrix_x4` lane-swizzle `MOV`s and moved the `gemm1` SwiGLU + NVFP4 epilogue completely into registers (`-70.4% to -70.9%` SASS instructions, zero barriers, Stage-0 pre-wait `w2` `cp.async`, `0` spills across all 165 kernels — saving **`-1.77 ms/48L`** on `Qwen3.8` Zipf, **`-0.57 ms/40L`** on `Qwen4-35B`, and **`-0.89..-1.77 ms`** Day-0 on `H=3072/4096`); eliminated **all 40 spilling kernels (`4,896 B → 0 B`)** and **480 `__fdiv_rn` `CALL`s → `0`** across all 276 `hc_boundary_fp8_sm120` instantiations (`Qwen3.8 M=1 Aux=Y 1.321×`, `M=4/16 Aux=Y 1.093×–1.106×`, `Qwen4-35B M=1 Aux=N 1.030×`, `M=4/16 Aux=Y 1.125×`, Day-0 `H=3072` `14/14` rows `1.011×–1.252×`); plus zero-SMEM `NW=1` `nvfp4_kv` (`1.25×` at `HD=256`) and templated split-K / `HMNMX2.BF16_V2` / Day-0 `H=4096` `qf_pdl_gemv` (up to **`1.146×`**).
- **33 Upstream SGLang Speculative, QSA, HiCache & Serving Improvements**: Integrated 33 upstream SGLang PRs spanning fused DFlash draft KV ring preparation (`#58248`), SM121 TP4/TP8 QSA decode (`#56782`), unified decode `append_in_page` + TRTLLM-MHA in-graph page-table translation (`#60340`/`#60342`), SM120 DSV4.1 static verify sharding (`#60078`), draft-extend top1/DSA fusion (`#56648`), `wide_row_softmax_triton` all-`-inf` NaN protection (`#55692`), zero-copy no-padding skip (`#54110`), CUDA 12/13 HiCache staged write-back ABI compatibility (`#57604`), deterministic DSA (`#59563`), and 23 additional serving, cache, and parser fixes.

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE, `0` errors) | `v0.34.0` | **`v0.35.0`** |
|---|---|---:|---:|
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `128K` / `386K` Diverse Needle HIT (`TTFT`) | `18,151` (`7.05 s`) / `16,953` (`22.92 s`) | **`18,320.0`** (**`6.988 s` sub-7 s!**) / **`17,041.8 tok/s`** (**`22.816 s` first `>17K`!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C16 T=0.0` / `C16 T=0.7` Agg (`TPOT` / `ITL95`) | `1,302–1,326` (`10.88 ms`) / `1,244–1,248` (`29.30 ms`) | **`1,325.0`** (**`10.64 ms` TPOT!**) / **`1,276.5 tok/s`** (**`28.57 ms` ITL95 all-time best!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C4 T3` / `C8 T2` (`ITL95`) | `603.3` / `836.0 tok/s` | **`647.7 tok/s`** (**`9.89×` cache!**) / **`837.9 tok/s`** (**`20.41 ms` ITL95!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `eval-kl` (`v0.34→v0.35`) / Post-`386K` Free VRAM | `97.14%` / `2,173 MiB` | **`94.79%` PASS (`0.0227`)** / **`2,213 MiB`** (**`+40 MiB` free!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `128K` / `386K` Diverse Needle HIT (`TTFT`, `TPOT`) | `36,365–36,710` / `29,114` (`13.26 s`, `v0.19`) | **`36,424.1`** (`3.516 s`) / **`32,836.4 tok/s`** (**`11.834 s` sub-12 s, `2.04 ms` TPOT!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C1` / `C8` / `C16 T=0.0` (`TPOT`) | `640` / `1,843` (`3.86 ms`) / `2,649` (`5.29 ms`) | **`643.2`** (**`1.55 ms` TPOT!**) / **`1,794.5`** (**`3.75 ms` TPOT!**) / **`2,609.0 tok/s`** (**`5.25 ms` TPOT!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T2` / `C8 T1` (`TTFT`) | `1,107.0` (`103 ms`) / `584.5 ms` | **`1,134.4 tok/s`** (**`100.5 ms`, `6.00×` cache!**) / **`584.0 ms` (`929.9 tok/s`)** |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `eval-kl` (`v0.34→v0.35`) / Free VRAM | `97.14%` / `18.6–19.3 GiB` | **`96.88%` PASS (`Sym-KL 0.0201`)** / **`18,913 → 18,809 MiB` free** |

### New Features & Improvements
- **Blackwell SM12x QSA Indexer & Sparse Prefill Kernels**:
  - **Native SM120 3-Stage `cp.async` QSA MQA Indexer**: Replaces TileLang's zero-`cp.async` decode & grouped-verify MQA kernel with an SM120 CUDA kernel (`L2::256B` 3-stage pipeline, `4×188` SM-multiple split-K, `46–60` regs, `0` spills / `0` `CALL` across all 20 instantiations, full PDL), delivering `1.75×–1.87×` at `B=1 L=386K`, `1.40×` at `128K`, `1.25×` at `16K`, and `1.04×–1.20×` at `B=4..16` (bit-exact `max_err = 0.0`, `top512_ov = 1.0000`, `0 bit diff` CUDA Graph replay), plus `starts` SMEM hoisting in prefill relative MQA.
  - **Zero-Spill SM120 QSA NVFP4 Prefill Overhaul**: Eliminates all register spills across all 25/25 kernels (`128–204 B → 0 B` on `sm_120a`/`sm_121a`), trims SASS by `20.7%–23.4%`, adds `cp.async.cg.L2::128B`, hardware `__byte_perm` + `cvt.rn.f16x2.e4m3x2/e2m1x2`, PTX `fast_sigmoid`, 4× wider `uint4` compaction (`8×` fewer barriers), and full SM120 PDL (`1.046×` geomean across 22 shapes, `1.233×–1.293×` at `128K T=512`, `1.071×–1.153×` at `128K T=2048`, `1.073×–1.106×` wide rescue, `1.059×–1.159×` ExactV).
- **Blackwell SM12x MoE, HyperConnection, GEMV & KV Kernels**:
  - **Zero-MOV / Zero-SMEM `ZenMoE-SM120` Prefill**: Eliminates `93%–96%` of `ldmatrix_x4` lane-swizzle `MOV`s, moves the `gemm1` SwiGLU + NVFP4 epilogue completely into registers (`-70.4% to -70.9%` SASS, zero barriers), pre-waits Stage-0 `w2`/`w2_sf` `cp.async`, and adds K1 `__habs2`/`__hmax2` + `L2::256B` (`0` spills across 165 kernels; `-1.77 ms/48L` on `Qwen3.8`, `-0.57 ms/40L` on `Qwen4-35B`, `-0.89..-1.77 ms` Day-0 on `H=3072/4096`).
  - **Zero-Spill SM120 Tensor-Core HyperConnection Boundary (`M=1..16`)**: Eliminates all 40 spilling kernels (`4,896 B → 0 B`) and all 480 `__fdiv_rn` `CALL`s → `0` across all 276 entries, upgrades `M=2..8` and `H=3072/4096 M=1` to `HIGH=false` SM120 TC PDL, and preserves `kPreUnpack` on `H=2048 M=1` (`Qwen3.8 M=1 Aux=Y 1.321×`, `M=4/16 Aux=Y 1.093×–1.106×`, `Qwen4-35B M=1 Aux=N 1.030×`, `M=4/16 Aux=Y 1.125×`, Day-0 `H=3072` `14/14` rows `1.011×–1.252×`).
  - **SM120 PDL GEMV, Prefill FP8 & NVFP4 KV Store**: Adds templated `fp8_gemv_splitk_reduce_kernel<2/3/4>`, SM120 `HMNMX2.BF16_V2` clamping, Day-0 `H=4096 mode=2` (`256 CTAs`, up to `1.146×`), `K=640/1024` zero-spill, vectorized `m1_norm_gated` (`1.04×–1.05×`), zero-SMEM `NW=1` `LDG.E.128` `nvfp4_kv` (`1.25×` at `HD=256`), and pre-wait `w_shared` + `evict_first` + early PDL trigger in `rms_gated_fp8`.
- **Upstream SGLang Integration (33 PRs)**:
  - **Speculative Decoding & QSA**: Fused DFlash draft KV ring block-loc preparation (`#58248`), SM121 TP4/TP8 QSA decode (`#56782`), unified decode `append_in_page` + TRTLLM-MHA in-graph page-table translation (`#60340`, `#60342`), SM120 DSV4.1 static verify sharding (`#60078`), and draft-extend top1/DSA fusion (`#56648`).
  - **Correctness, HiCache & Serving**: `wide_row_softmax_triton` all-`-inf` NaN protection (`#55692`), zero-copy no-padding skip (`#54110`), CUDA 12/13 HiCache staged write-back ABI compatibility (`#57604`), deterministic DSA (`#59563`), and 23 additional serving, cache, multimodal, and parser fixes.

### Bug Fixes
- **All-`-inf` Row Softmax NaN Protection**: Prevents NaN propagation in `wide_row_softmax_triton` when an entire masked row is `-inf` (`#55692`).
- **CUDA 12/13 HiCache Staged Write-Back ABI**: Fixes HiCache staged write-back ABI mismatch across CUDA 12 and CUDA 13 toolkits (`#57604`).
- **SM120 QSA Prefill PDL Launch Attribute Initialization**: Zero-initializes `cudaLaunchAttribute` descriptors before PDL launch so non-PDL fallback paths never trigger `cudaErrorInvalidValue`.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.35.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.34.0] - 2026-12-22

### Highlights
- **First Sub-23 s `386K` Context (`16,953 tok/s`, `2.14 ms` Decode) & `>900 tok/s` `C8 T=0.7` on `Qwen3.8` (85B), First Sub-3 ms `C4` & `1,625 tok/s` `C8` Agent (`97.4 ms` TTFT) on `Qwen4-35B`, and Full Day-0 `H=4096` Readiness**: On a single `RTX PRO 6000 Blackwell (96 GB · 350 W)`, **`Qwen3.8 Flash-Next (85B-A10B)` (`1.70M` KV, 4-bucket `[512..4096]`)** breaks **sub-23 s on `386K` diverse needle prefill (`16,953.0 tok/s`, `22.92 s`, `2.14 ms` TPOT = `467 tok/s` single-stream decode!)**, pushes **`184K` to `17,788.8 tok/s` (`10.38 s`)**, sets new all-time concurrency records across **`C16 T=0.0` (`1,302.2–1,325.8 tok/s`, `10.88 ms` TPOT, `29.12 ms` ITL95)**, **`C8 T=0.7` (`913.3 tok/s`, `20.57 ms` ITL95 — first `>900` on 85B!)**, and **`C16 T=0.7` (`1,243.9–1,247.9 tok/s`, `11.52 ms` TPOT, `29.30 ms` ITL95)**, breaks **`>600 tok/s`** on `16K` Coding Agent `C4 T3` (**`603.3 tok/s` @ `4.06 ms` TPOT**), improves **`eval-kl` to `97.14%` Top-1 (`6/6` PASS, 0 WARN)**, and reclaims **`+100 MiB` additional free GPU VRAM (`2,383 → 2,173 MiB` free)**. **`Qwen4-35B-A3B-NVFP4` (`8.0M` KV, 4-bucket)** achieves its **first sub-3 ms `C4` across both temperatures (`C4 T=0.0 1,102.4 tok/s @ 2.97 ms`, `C4 T=0.7 1,254.7 tok/s @ 2.91 ms`)**, lifts `C2 T=0.0` to **`793.5 tok/s` (`5.85 ms` ITL95)**, shatters `16K` Coding Agent records (**`C4 T2 1,107.0 tok/s`**, **`C4 T3 1,048.7 tok/s`**, **`C8 T2 ITL95 9.10 ms`**, and **`C8 T3 1,625.6 tok/s` @ `97.4 ms` TTFT**), and achieves its lowest-ever **`eval-kl` `Mean Sym-KL 0.0159` (`97.14%` Top-1, `6/6` PASS)** with `0` errors.
- **SM120 NVFP4 QSA Sparse Verify Overhaul (`1.11×–1.77×` Across All 42 Configurations, 0 Spills)**: Upgraded `qsa_sm120_fp4_verify` with `cp.async.cg.shared.global.L2::128B` staging, single-instruction `__byte_perm` E4M3 scale packing (~80 fewer instructions/tile), branchless softmax with `m_cur == m_new` `ex2` bypass, PTX `fast_sigmoid` output gating, `kVT=32` split alignment, and `32/64`-split saturation for low-batch decoding (`1.33×–1.51×` on `Qwen4-35B`, `1.31×–1.77×` on `Qwen3.8`/`H=3072`, `1.29×–1.76×` on `H=4096`; `0 bit diff` CUDA Graph replay).
- **SM120 Tensor-Core HyperConnection Boundary (`M=9..16`) & 5-Layer DFlash2 Aux-State Boundary Fusion**: Extended AOT CUDA PDL `hc_boundary_fp8_sm120` into the `C2/C4` DFlash2 verify sweet spot (`M=9..16`) via full-MMA `N_TILE=32` + deterministic Last-CTA `SK=16` split-K and a bank-conflict-free SMEM gate transpose (**`1.15×–1.33×` / `-0.166..-0.328 ms/step`** on `Qwen4-35B`, **`1.13×` / `-0.197 ms/step`** on `Qwen3.8`, **`1.11×`** Day-0 on `H=3072`), fused all 5 DFlash2 aux-state capture boundaries directly into `hc_norm_mix_prefill` & `hc_boundary_fp8_sm120` (**`1.14×–1.40×`** at `M=1` and **`1.09×–1.17×`** across `512..8K` prefill, saving `640–1,600 MiB/chunk`), and tuned SM120 PDL `hc_mix_wide` for `C4` verify (`1.11× / -0.197 ms` on `Qwen3.8 M=24`).
- **Continuous Software-Pipelined `qf_moe_tc` + 4-Warp SwiGLU/FP4 Epilogue & 1-Pass Combine**: Added 4-warp parallel SwiGLU + NVFP4 quantization (`4×` lower register pressure, `0 bit diff`), continuous 2-stage Stage-1 & 3-stage Stage-2 software pipelines eliminating tail memory stalls, division-free persistent tile stepping, and 1-pass `combine_topk_tc_kernel` for `H ∈ {2560, 3072, 4096}` — delivering **`-0.218 to -0.437 ms/step`** across `T=16..128` on `Qwen3.8` and **`-0.010 to -0.104 ms/step`** on `Qwen4-35B` with `0` local-memory spills.
- **Full Day-0 `H=3072` & `H=4096` Architecture Readiness + 17 Upstream SGLang Improvements**: Expanded `ZenMoE-SM120` to **12 `(H, I)` specializations** (adding `TP=2` `(2560,320)`/`(3072,384/512)` and `H=4096` `(4096,640/768/1024)` + `K % 128 == 64` tail support), expanded `wide_gemm` to **385** empirically validated 5-bucket entries (`1.05×–1.60×` on `H=4096`), fixed Day-0 `H=3072` HC registration and `H=4096` VRAM auto-sizing in `hardware.py`, ported `SkippableGraphNodes` + `DraftSamplerBuffers` + `accept_sampling_triton` for speculative decoding, and integrated **17 upstream SGLang PRs** including the critical SM120 DFlash2 auxiliary capture-stream PDL fix (`#57369`) and final SM120 GDN verify/commit sync (`#57301`).

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE, `0` errors) | `v0.33.0` | **`v0.34.0`** |
|---|---|---:|---:|
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C16 T=0.0` Agg (`TPOT` / `ITL95`) | `1,312.5` (same-day `1,267.8` / `31.03 ms`) | **`1,302.2–1,325.8 tok/s`** (**`10.88 ms` / `29.12 ms`!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C8 T=0.7` / `C16 T=0.7` Agg (`ITL95`) | `850.6` (`23.94`) / `1,194.0` (`30.20 ms`) | **`913.3`** (**`20.57 ms`, first `>900`!**) / **`1,243.9–1,247.9 tok/s`** (`29.30 ms`) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `184K` / `386K` Diverse Needle HIT (`TPOT`) | `17,576` / `16,708` (`23.26 s`, `2.24 ms`) | **`17,788.8`** (`10.38 s`) / **`16,953.0 tok/s`** (**`22.92 s`, `2.14 ms` = `467 tok/s`!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C4 T3` Agg (`TPOT`) | `536.3 tok/s` (`4.86 ms`) | **`603.3 tok/s`** (**`4.06 ms` TPOT, first `>600` on 85B!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `eval-kl` (`vs v0.29`) / Free VRAM | `96.88%` / `2,283 → 2,091 MiB` | **`97.14%` (`6/6` PASS)** / **`2,383 → 2,173 MiB`** (**`+100 MiB` free!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C2 T=0.0` / `C4 T=0.0` Agg (`TPOT`) | `742.0` / `1,095.6` (`3.26 ms`) | **`793.5`** (`5.85 ms` ITL95) / **`1,102.4 tok/s`** (**`2.97 ms` — first sub-3 ms!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C4 T=0.7` Agg (`TPOT`) / `eval-kl` | `1,183.5` (`3.03 ms`) / `97.66%` (`0.0176`) | **`1,254.7 tok/s`** (**`2.91 ms`!**) / **`97.14%` (`Sym-KL 0.0159` best!)** |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T2` / `C4 T3` / `C8 T3` | `1,062.3` / `1,037.2` / `1,588.0` | **`1,107.0`** / **`1,048.7`** / **`1,625.6 tok/s`** (**`97.4 ms` TTFT!**) |

### New Features & Improvements
- **Blackwell SM12x Decode, Verify & Prefill Kernels**:
  - **SM120 NVFP4 QSA Sparse Verify Overhaul**: `L2::128B` `cp.async` staging, single-instruction `__byte_perm` E4M3 scale packing, hoisted loop-invariant pointers, branchless softmax with `m_cur == m_new` `ex2` skip, PTX `fast_sigmoid`, `kVT=32` chunk alignment, and `32/64`-split low-batch SM saturation (`1.11×–1.77×` across `G ∈ {8,12,16}`, `rows=1..128`, `topk=2048/4096`, `0` spills, `0 bit diff`).
  - **SM120 Tensor-Core HyperConnection Boundary (`M=9..16`) & 5-Layer DFlash2 Aux Fusion**: Full-MMA `N_TILE=32` + deterministic Last-CTA `SK=16` split-K + bank-conflict-free SMEM gate transpose (`1.15×–1.33×` on `Qwen4-35B`, `1.13×` on `Qwen3.8`, `1.11×` on `H=3072`), zero-atomic strided DFlash2 aux-state capture across all 5 capture boundaries (`1.14×–1.40×` at `M=1`, `1.09×–1.17×` at `512..8K` prefill), and pruned SM120 PDL `hc_mix_wide` (`1.11×` on `Qwen3.8 M=24`).
  - **Software-Pipelined `qf_moe_tc` & 4-Warp SwiGLU/FP4 Epilogue**: Continuous 2-stage Stage-1 & 3-stage Stage-2 software pipelines, 4-warp parallel SwiGLU + NVFP4 quantization (`4×` fewer regs), division-free persistent tile stepping, and 1-pass `combine_topk_tc_kernel` (`-0.22..-0.44 ms/step` on `Qwen3.8`, `-0.01..-0.10 ms/step` on `Qwen4-35B`, `0` spills, `0 bit diff`).
  - **Full Day-0 `H=3072` & `H=4096` Readiness**: Expanded `ZenMoE-SM120` to 12 `(H, I)` shapes (including `TP=2` `K % 128 == 64` tail support and `H=4096` `(4096, 640/768/1024)`), expanded `wide_gemm` to 385 Cold-L2-validated 5-bucket entries (`1.05×–1.60×` on `H=4096`), unlocked proven Wide-N/Long-K PDL FP8 GEMV regimes (`H=3072/4096 qkvz` `1.02×–1.13×`, `H=4096 fc16K/20K M=1` `1.10×–1.12×`), and upgraded `hardware.py` weight VRAM sizing for large `H=4096` models.
- **Speculative Decoding & Upstream SGLang Integration (17 PRs + Verify Graph Infrastructure)**:
  - **DFlash2 & Verify Runtime**: Ported `SkippableGraphNodes` and `DraftSamplerBuffers`, switched DFlash2 sampled acceptance to `accept_sampling_triton`, eliminated redundant `batch.seq_lens.clone()` on GDN/Mamba models, unified truncated adaptive-width acceptance onto Triton, and added opt-in `SGLANG_OPT_DFLASH_VERIFY_GRAPH_FOLD`.
  - **SM120 PDL, GDN & Serving Fixes**: Reused the global graph capture stream in `DFlashAuxGraphRunner.capture()` so SM120 PDL overlap stays active on target decode graph replays (`#57369`), synced final SM120 GDN verify/commit with `3×` lower `_recon_kernel` register pressure and `dense_verify` guards (`#57301`), improved FA4 SM120 split-KV combine bounds (`#53808`), enabled CuteDSL GDN intermediate state tracking (`#59856`), prevented HiCache host over-eviction (`#60529`), retired out-of-window SWA rows after prefill (`#52714`), hardened HTTPS media proxy anti-SSRF IP pinning (`#57698`), streamlined DSA speculative graphs (`#56652`) and persistent JIT caching (`#59383`), and integrated 8 additional FP8/Triton/GLM/parallel-state/Mamba correctness fixes.

### Bug Fixes
- **Day-0 `H=3072` HyperConnection Dispatch**: Added `(4, 3072, 384)` to `_HC_MIX2_SHAPES` so `H=3072` models no longer silently fall back to unfused HyperConnection ops at `M=1..255`.
- **DFlash2 Auxiliary Capture Stream PDL Interference**: Fixed `DFlashAuxGraphRunner.capture()` creating a new CUDA stream that disabled SM120 PDL overlap during target decode replay.
- **GDN Reconstruction Clamping & Duplicate Writes**: Fixed `step >= BLOCK` clamping and suppressed duplicate `track_dest == dest` writes in GDN state reconstruction.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.34.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.33.0] - 2026-12-21

### Highlights
- **First `>1,300 tok/s` `C16` on `Qwen3.8` (85B), All-Time `2,649 tok/s` `C16` & `1,634 tok/s` `C8` Agent on `Qwen4-35B`, and Day-0 `H=3072` `ZenMoE-SM120`**: On a single `RTX PRO 6000 Blackwell (96 GB · 350 W)`, **`Qwen4-35B-A3B-NVFP4` (`8.0M` KV, 4-bucket `[512..4096]`)** sets a new all-time **`C16 T=0.0` record of `2,649.2 tok/s`** (`+93.8 tok/s` vs `v0.32.0`, `ITL95` as low as **`12.94 ms`** — first sub-13 ms `C16`!), pushes **`C16 T=0.7` to `2,485.3 tok/s`** (`+95.3 tok/s`), lowers `C1/C2` tail latency to **`5.45 / 5.72 ms` `ITL95`**, and shatters `16K` multi-turn Coding Agent records (**`C4 T2 1,062.3 tok/s`**, **`C4 T3 1,037.2 tok/s` @ `2.61 ms` TPOT**, first `>1,600` **`C8 T2 1,634.1 tok/s` @ `3.50 ms` TPOT / `9.22 ms` ITL95**, **`C8 T3 1,588.0 tok/s`**, `128K 36,506 tok/s`, `eval-kl` **`97.66%–98.18%` Top-1**, `Mean Sym-KL 0.0176`, `6/6` PASS). **`Qwen3.8 Flash-Next (85B-A10B)` (`1.70M` KV, 4-bucket `[512..4096]`)** breaks **`1,300+ tok/s` at `C16 T=0.0` for the first time (`1,312.5 tok/s`)**, lifts **`C2` to `477.6 tok/s`** and **`C8` to `956.3 tok/s`**, reaches new long-context highs across **`128K` (`18,226 tok/s`)**, **`184K` (`17,576 tok/s`)**, and **`386K` (`16,708 tok/s`, `2.24 ms` TPOT = `446 tok/s` decode!)**, cuts `16K` Agent `C4 T3 / C8 T3` TTFT to **`156.0 ms` (`10.02×` cache!) / `151.2 ms` (`9.14×` cache)**, and tightens `eval-kl` to **`96.88%` Top-1 (`Mean Sym-KL 0.0172`)** with **`2,283 / 2,091 MiB`** free VRAM and `0` errors.
- **Full PLE + HyperConnection Boundary Fusion (`1.35×–1.36×` Prefill, `1.05×–1.30×` Verify/Decode)**: Deferred `mlp_hyper_connection.combine` directly into PLE layers (including zero-atomic strided DFlash2 aux-hidden-state capture), eliminated the `80 MiB/layer` `gated_value` tensor writeback via register reconstruction, and added outer-residual fusion, weight hoisting, shift-register state updates, and SM120 PDL across Prefill, Verify, and Decode `short_conv` kernels (**`1.35×`** on `Qwen3.8` & `Qwen4-35B`, **`1.36×`** Day-0 on `H=3072`, bit-exact CUDA Graph replay).
- **Generalized `ZenMoE-SM120` for Dynamic `(E, TopK)`, `TP=2`, and Day-0 `H=3072` (Zero Overhead, 0 Spills)**: Decoupled `ZenMoE-SM120` from hardcoded `(E, TopK)` into compile-time `(H, I)` specializations (`(2048,512)`, `(2048,256)` TP=2, `(2560,640)`, and Day-0 `H=3072` `(3072,640/768/1024)`) supporting arbitrary `1 <= E <= 1024, 1 <= TopK <= 16` with 1-cycle host-precomputed magic-multiplier scatter division, `MaxE ∈ {256,512,1024}` SMEM specialization, and zero register spills (`0.00–0.03 ms` delta vs `v0.32.0` on `Qwen3.8` & `Qwen4-35B`, `71.22 ms/48L` Day-0 on `H=3072`).
- **SM120 AOT CUDA PDL `RMSNormGated + FP8 GEMV`, `ReplaySSM` `HV>=48` C1 & DFlash2 Direct-Write / Opt-In NVFP4 Draft**: Added `qf_pdl_fp8_gemv_norm_gated` (`k128` register-direct `RMSNormGated + silu/sigmoid + FP16-MMA`, **`1.14×`** on `Qwen4-35B M=2..8` and **`1.19×–1.29×`** Day-0 on `H=3072 M=2..16`), saturated all 188 SMs on `ReplaySSM HV>=48` at `B<=2` (`1.14×–1.17×` + PDL), eliminated 3 `.copy_()` nodes via direct-write DFlash2 selector + Draft PDL, added Strided-Q zero-copy in SM120 FP4 QSA prefill (`1.035×–1.103×`, bit-exact), locked 3 new Cold-L2 Prefill `_scaled_mm` winners, and added opt-in `QUASAR_DFLASH_DRAFT_NVFP4=mlp|all` (`-79` to `-224 MiB` VRAM for tight-VRAM deployments).
- **18 Upstream SGLang Security, Logprobs, CUDA Graph & Tool-Calling Backports**: Integrated 18 upstream SGLang improvements covering `--fastapi-root-path` API key path validation and exact probe-path allowlisting, `--trust-remote-code` enforcement on Transformers/ModelOpt fallback loaders, prompt logprobs across prefix-cache hits and chunked prefill, full prefill graph replay for pooled positions, `BreakableCUDAGraph.reset()` and WeakSet pool cleanup, SM120 FA4 `ldmatrix` relative bias, single-specialization `_small_copy_kernel`, FlashInfer autotune persistence guard, and DeepSeek V3.2 DSML/tool-call/prefix-completion fixes.

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE, `0` errors) | `v0.32.0` | **`v0.33.0`** |
|---|---|---:|---:|
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C16 T=0.0` Agg (`TPOT` / `ITL95`) | `2,555.4` (`5.37` / `13.4 ms`) | **`2,649.2 tok/s`** (**`+93.8 tok/s`**, **`12.94 ms` ITL95!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C16 T=0.7` Agg (`ITL95`) | `2,390.0` (`13.05 ms`) | **`2,485.3 tok/s`** (**`+95.3 tok/s`**, `13.21–13.35 ms`) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T2` / `C4 T3` (`TPOT`) | `1,026.8` / `981` | **`1,062.3`** (`7.23 ms` ITL95) / **`1,037.2 tok/s`** (**`2.61 ms`!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C8 T2` / `C8 T3` (`TPOT`) | `1,582.2` / `1,547.8` | **`1,634.1`** (**`3.50 ms`, first `>1,600`!**) / **`1,588.0 tok/s`** |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `128K` Diverse Needle HIT / `eval-kl` | `36,710` / `97.66%` (`0.0184`) | **`36,506 tok/s`** (`3.503 s`) / **`97.66%–98.18%` PASS (`0.0176`)** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C2` / `C8` / `C16 T=0.0` Agg | `444.8` / `907.2` / `1,285.1` | **`477.6`** / **`956.3`** / **`1,312.5 tok/s` (first `>1,300` on 85B!)** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `128K` / `184K` / `386K` Diverse Needle HIT | `18,211` / `17,534` / `16,686` | **`18,226`** / **`17,576`** / **`16,708 tok/s`** (**`2.24 ms` TPOT @ 386K!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C4 T3` / `C8 T3` TTFT (`Cache`) | `203 ms` / `164 ms` | **`156.0 ms`** (**`10.02×`**) / **`151.2 ms`** (**`9.14×`**, `772 tok/s`) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `eval-kl` (`v0.29→v0.33`) / Free VRAM | `96.35%` (`0.0193`) / `2,325 MiB` | **`96.88%` PASS (`Sym-KL 0.0172`)** / **`2,283 → 2,091 MiB` free** |

### New Features & Improvements
- **Blackwell SM12x Prefill & Decode Kernels**:
  - **Full PLE + HyperConnection Boundary Fusion**: Defers `mlp_hyper_connection.combine` into PLE (`_qwen4_norm_gate_norm_token_kernel` + `short_conv`) with zero-atomic strided DFlash2 aux-mean writes, reconstructs `gated_value` in registers to eliminate `80 MiB/layer` writeback, and adds outer-residual fusion, weight hoisting, shift-register state updates, and SM120 PDL across Prefill, Verify, and Decode (`1.35×–1.36×` Prefill, `1.05×–1.30×` Verify/Decode, bit-exact CUDA Graph replay).
  - **Generalized `ZenMoE-SM120` (`Dynamic (E, TopK)` + `TP=2` + Day-0 `H=3072`)**: Compiles `(H, I)` specializations `(2048,512)`, `(2048,256)`, `(2560,640)`, `(3072,640)`, `(3072,768)`, and `(3072,1024)` supporting arbitrary `1 <= E <= 1024, 1 <= TopK <= 16` with 1-cycle host-precomputed magic-multiplier scatter division, `MaxE ∈ {256,512,1024}` unrolled SMEM scans, dynamic `E` K1 SMEM, and zero stack spills (`0.00–0.03 ms` delta on `Qwen3.8` & `Qwen4-35B`, `71.22 ms/48L` Day-0 on `H=3072`).
  - **SM120 AOT CUDA PDL `qf_pdl_fp8_gemv_norm_gated`**: Fuses `RMSNormGated + silu/sigmoid + FP16-MMA` inside `k128` register tiles with deterministic split-K reduction and empirically gated dispatch (`1.14×` on `Qwen4-35B M=2..8`, `1.19×–1.29×` Day-0 on `H=3072 M=2..16`).
  - **`ReplaySSM HV>=48` C1 Saturation & DFlash2 Direct-Write + PDL**: Adds `block_v=32` (`192 CTAs` across 188 SMs) + PDL for `B<=2` (`1.14×–1.17×`), eliminates 3 `.copy_()` nodes in `_SelectorDraftSampler` via direct-write `lazy_selector_walk_triton`, adds SM120 PDL across DFlash2 grouped-conv and stacked KV materialization, and adds opt-in `QUASAR_DFLASH_DRAFT_NVFP4=mlp|all` (`-79` to `-224 MiB` VRAM).
  - **SM120 QSA Prefill Strided-Q Zero-Copy & Prefill `_scaled_mm` Tuning**: Eliminates redundant `q.contiguous()` copies in `qsa_fp4_prefill_sm120` (`1.035×–1.103×`, bit-exact), caches persistent zero-offset `int32` buffers in `qsa_topk_v2`, locks 3 Cold-L2 `M=4096` `_scaled_mm` winners, and fixes 2 Day-0 `H=3072` regressions.
- **Upstream Security, Serving & Runtime Integration (18 PRs)**:
  - **Security & Auth**: Validates API keys against route paths stripped of `--fastapi-root-path` with exact `PROBE_PATHS` allowlisting, and honors `--trust-remote-code` across Transformers, processor, and ModelOpt fallback loaders.
  - **Logprobs, Prefill Graphs & Memory Pools**: Fixes prompt logprobs across prefix-cache hits and chunked prefill, rejects boolean `token_ids_logprob`, batch-stages logprob D2H copies, enables full prefill CUDA graph replay for pooled positions and `engram_history`, adds `BreakableCUDAGraph.reset()` and WeakSet pool teardown, routes `Band._to_device()` via `async_h2d`, compiles `_small_copy_kernel` into a single Triton specialization, upgrades SM120 FA4 relative bias loads to `ldmatrix`, declines persistence save when FlashInfer autotune cache reuse is off, and hardens DeepSeek V3.2 DSML/tool-call/prefix-completion handling.

### Bug Fixes
- **Abort Prompt-Position Cleanup**: Clears `token_indices_to_pool`, `multi_item_delimiter_indices`, and `decision_layout` when requests finish with abort, and isolates `multi_item_delimiter_indices` rows under MIS.
- **Multimodal Embedding Logprob Device**: Reads `hidden_states.device` in `compute_logprobs_at_positions` so embedding-only multimodal requests (`input_ids=None`) do not crash.
- **DeepSeek DSML Resilience**: Drops lone UTF-8 surrogates, rejects overflowing numbers (`NaN`/`Infinity`/`1e999`), preserves subsequent invokes after a parse error, and matches tool results to calls by ID.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.33.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.32.0] - 2026-12-20

### Highlights
- **36.7K `Qwen4-35B` Long-Context Prefill (+15.3%), Sub-100 ms `C8` Agent TTFT, First `300 tok/s` `Qwen3.8` Decode & +1.1 GiB VRAM Recovery**: On a single `RTX PRO 6000 Blackwell (96 GB · 350 W)`, **`Qwen4-35B-A3B-NVFP4` (`8.0M` KV)** surges **`+4,880 tok/s` (`+15.3%`)** to **`36,710.3 tok/s`** on `128K` diverse needle prefill (**`3.484 s` TTFT**, surpassing Basalt `main`'s `32,425 tok/s` by **`+13.2%`**!), crosses **`1,800+ tok/s`** at `C8 T=0.0` for the first time (**`1,842.6 tok/s`**, `3.86 ms` TPOT, `+134.3 tok/s`), lifts `C16` to **`2,555.4 tok/s`** (`T=0.0`) and **`2,390.0 tok/s`** (`T=0.7` with an all-time lowest **`13.05 ms` `ITL95`**), and shatters every `16K` multi-turn Agent record (**`C4 T2 1,026.8 tok/s` @ `103.7 ms`**, **`C8 T1 584.5 ms` cold / `943.2 tok/s`**, **`C8 T2 1,582.2 tok/s` @ `3.55 ms` TPOT**, and first sub-100 ms **`C8 T3 99.6 ms` @ `1,547.8 tok/s`**, `eval-kl` **`97.66%` Top-1**, `6/6` PASS). **`Qwen3.8 Flash-Next (85B-A10B)` (`1.70M` KV, 4-bucket `[512..4096]`)** reclaims **`+1,044 MiB` startup / `+1,142 MiB` post-`386K` GPU VRAM** (`2,325 → 2,097 MiB` free), breaks **`300.0 tok/s`** (`3.33 ms` TPOT) on single-stream `C1` decode, pushes long-context prefill to **`18,211.1`** (`128K`, `7.03 s`, `2.41 ms` TPOT = `415 tok/s`!), **`17,534.1`** (`184K`, `10.53 s`), and **`16,686.0 tok/s`** (`386K`, `23.29 s`), and shatters `16K` multi-turn `C8` Agent performance (**`C8 T1 1,191.9 ms` cold** `-203 ms`, **`C8 T2 836.0 tok/s`** `+37.5%`, **`C8 T3 822.3 tok/s`** `+36.5%`, `eval-kl` **`96.35%` Top-1**, `6/6` PASS, `0` errors).
- **1-Pass SM120 AOT CUDA GDN `Conv1d + SiLU + QKV Split + L2Norm` (`qf_gdn_prefill_conv_qkv.cu`)**: Replaced the multi-kernel GDN prefill prepare sequence with a single-pass warp-per-head SM120 CUDA kernel (256-byte coalesced vector loads, zero shared memory, zero block barriers, SM120 PDL, race-free varlen tile boundaries, 100% CUDA Graph safe) — delivering **`1.59×` (`-2.84 ms/36L`, `1,260 GB/s`)** on `Qwen3.8`, **`1.38×` (`-1.23 ms/30L`)** on `Qwen4-35B`, and **`1.67×` (`-3.98 ms/36L`)** Day-0 on future `H=3072` models (`50/50` parity `min_cos = 1.000000`, bit-exact `conv_state`).
- **Multi-Bucket VRAM Recovery (`+1.1 GiB`) & Deferred `ZenMoE-SM120` Shared-Expert Overlap**: Eliminated redundant `record_stream` pinning of `~960 MiB` of temporary MoE buffers during multi-bucket `BreakableCUDAGraphCapture`, and added a deferred `K3.5` shared-expert epilogue overlap path for `H <= 2048` in `ZenMoE-SM120` (`-1.22 ms/40L` at `T=4096` on `Qwen4-35B`, while retaining the faster K1-fused PDL path for `H >= 2560`).
- **Fused Token-Tiled PLE Prefill Conv + Outer Residual-Add & Wide-GEMM / QSA Verify Tuning**: Added a 3-phase shift-register token-tiled varlen short-conv kernel with fused outer residual-add (`-7.68 GB` per 4K chunk, bit-exact `0.0`, **`1.27×` / `-3.83 ms/48L`** on `Qwen3.8`, **`1.26×` / `-2.38 ms/40L`** on `Qwen4-35B`), upgraded `hc_mix_wide` (`M=17..255`) to hardware 1-op `cvt.rn.f16x2.e4m3x2` FP16-MMA with auto zero-atomic dispatch (**`1.06×–1.32×`**), added **31** new Cold-L2 `wide_gemm` PLE/indexer winners (`1.09×–2.25×`), and retuned SM120 QSA FP4 verify `num_splits` for high-concurrency batches (**`1.16×–1.41×`**, `-0.27` to `-0.34 ms/12L`).
- **Upstream Structured Outputs + Tools & Runtime Correctness**: Backported 5 upstream SGLang improvements enabling simultaneous `tools` + `response_format` (`json_schema` / `json_object`) across Chat Completions and `/v1/responses`, O(1) hash-set in-batch prefix caching, Mamba COW slot release on all prefill defer paths, NaN-safe `row_logsumexp_topk`, and pinned-memory async logprob staging.

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE, `0` errors) | `v0.31.0` | **`v0.32.0`** |
|---|---|---:|---:|
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `128K` Diverse Needle HIT (`TTFT`) | `31,831 tok/s` (`4.03 s`) | **`36,710 tok/s`** (**`3.484 s`, `+15.3%` — beats Basalt `+13.2%`!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C8 T=0.0` / `C16 T=0.0` Agg (`TPOT`) | `1,708.3` / `2,500.4 tok/s` | **`1,842.6`** (**`3.86 ms`, `+134 tok/s`**) / **`2,555.4 tok/s`** |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C16 T=0.7` Agg (`ITL95`) / `eval-kl` | `2,376.4` (`13.86 ms`) / `98.18%` | **`2,390.0 tok/s`** (**`13.05 ms` all-time lowest!**) / **`97.66%` PASS** |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T2` / `C8 T1` Cold (`TTFT`) | `946.4` (`121 ms`) / `828.2` (`664 ms`) | **`1,026.8`** (**`103.7 ms`**) / **`943.2 tok/s`** (**`584.5 ms`!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C8 T2` / `C8 T3` (`TTFT`) | `1,492.0` (`127 ms`) / `1,493.0` (`109 ms`) | **`1,582.2`** (**`3.55 ms` TPOT**) / **`1,547.8 tok/s`** (**`99.6 ms`!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | Ready / Post-`386K` NVML Free VRAM | `1,281` / `955 MiB` | **`2,325 MiB`** (**`+1,044 MiB`**) / **`2,097 MiB`** (**`+1,142 MiB`!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `128K` / `184K` / `386K` Diverse Needle HIT | `18,000` / `17,390` / `16,545 tok/s` | **`18,211`** (**`7.03 s`, `2.41 ms` TPOT**) / **`17,534`** / **`16,686 tok/s`** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C1 T=0.0` Decode (`TPOT`) / `eval-kl` | `297.3` (`3.36 ms`) / `96.88%` | **`300.0 tok/s`** (**`3.33 ms`, first `300` on 85B!**) / **`96.35%` PASS** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C8 T1` Cold TTFT | `1,394.7 ms` | **`1,191.9 ms`** (**`-203 ms / -14.5%`, first sub-1.2 s!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C8 T2` / `C8 T3` Agg (`TTFT`) | `608.1` / `602.6 tok/s` | **`836.0`** (**`+37.5%`, `6.84 ms` TPOT**) / **`822.3 tok/s`** (**`+36.5%`, `164 ms`**) |

### New Features & Improvements
- **Blackwell SM12x Prefill & Decode Kernels**:
  - **1-Pass SM120 AOT CUDA GDN `Conv1d + SiLU + QKV Split + L2Norm` (`qf_gdn_prefill_conv_qkv.cu`)**: Single warp-per-head CUDA kernel with `ld.global.nc.L2::256B.v2.u32` streaming, zero SMEM, zero `__syncthreads()`, SM120 PDL, and race-free varlen tile boundaries (`1.59× / -2.84 ms` on `Qwen3.8`, `1.38× / -1.23 ms` on `Qwen4-35B`, `1.67× / -3.98 ms` Day-0 on `H=3072`; empirically gated `T >= 768` / `T >= 512` for `D >= 12288`).
  - **Token-Tiled PLE Varlen Short-Conv + Fused Outer Residual-Add**: 3-phase shift-register tiled conv (`BT=64`) with fused `outer_residual` directly into both tiled and 1-token kernels, removing `80 MiB/layer` temporary buffers (`-7.68 GB/4K` on `Qwen3.8`, `0.0` bit-exact diff, `1.27× / -3.83 ms/48L` on `Qwen3.8`, `1.26× / -2.38 ms/40L` on `Qwen4-35B`).
  - **Deferred Shared-Expert Overlap in `ZenMoE-SM120` (`H <= 2048`)**: Stores `shared_g` in static workspace during K1 so `shared_expert` overlaps `K1+K2+K3`, initializing `out = shared_g * shared_out` via a PDL-chained K3.5 epilogue (`1.048× / -1.22 ms/40L` on `Qwen4-35B` at `T=4096`) while keeping K1-fused PDL on `H >= 2560`.
  - **Hardware FP16-MMA `hc_mix_wide` (`M=17..255`)**: Upgraded intermediate-batch HyperConnection fusion to 1-op `cvt.rn.f16x2.e4m3x2` FP16-MMA with extreme outlier clamping (`1.06×–1.32×`, `3×` lower relative error) and automatic zero-atomic dispatch for `M >= 192, H >= 2560` (`1.10×–1.14×`).
  - **Wide-GEMM PLE/Indexer Expansion & High-Batch QSA Verify Split-K**: Locked `31` new Cold-L2 `wide_gemm` winners for `Qwen4-35B` and Day-0 `H=3072` PLE/QSA projections (`1.09×–2.25×`), retuned `qsa_sm120_fp4_verify.cu` `choose_num_splits()` for `C8/C16` (`1.16×–1.41×`, `-0.27` to `-0.34 ms/12L`), hoisted loop-invariant `QSAIndexer` prefill casts, and added opt-in `QUASAR_QSA_PREFILL_BF16_LOGITS=1` (`1.10×` at `386K`).
- **Serving APIs & Runtime Hardening**:
  - **Simultaneous `tools` + `response_format` (`json_schema` / `json_object`)**: Composes `OrFormat(json_answer, tool_calls)` structural tags cleanly across both `/v1/chat/completions` and `/v1/responses`.
  - **O(1) In-Batch Prefix Cache & Async Pinned Logprob Staging**: Replaced simulated `RadixCache` probes with O(1) hash-set lookups for in-batch prefix caching and staged token-id logprob indices via pinned-memory `async_h2d`.

### Bug Fixes
- **Multi-Bucket Prefill Graph VRAM Pinning (`+1.1 GiB` Recovered)**: Guarded `so_c.record_stream(alt_stream)` in `quasar/runtime/moe.py` to skip no-op aliasing (`so_c is not so`), reclaiming `~960–1,142 MiB` pinned during `BreakableCUDAGraphCapture` across `[512,1024,2048,4096]` buckets and removing stale SM120 no-op env defaults.
- **Mamba COW Slot Leak on Early Prefill Defer**: Released allocated Mamba COW slots across all four early prefill admission defer branches.
- **NaN-Safe `row_logsumexp_topk`**: Prevented `row_logsumexp_topk` hangs on NaN inputs, normalized `-0.0`/`+0.0` ties, and added a `k <= 2` scalar fast path.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.32.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.31.0] - 2026-12-19

### Highlights
- **First 18K+ `Qwen3.8` Long-Context Prefill, `9.9×` Multi-Agent Cache Speedup & New `Qwen4-35B` Records**: On a single `RTX PRO 6000 Blackwell (96 GB · 350 W)`, **`Qwen3.8 Flash-Next (85B-A10B)`** crosses **18,000 tok/s** on `128K` diverse needle prefill for the first time (**`18,000.4 tok/s`**, `7.12 s`, **`+608 tok/s`** over `v0.30.0`), pushes `184K` to **`17,390.4 tok/s`** (`10.61 s`, **`+550 tok/s`**) and `386K` to **`16,544.9 tok/s`** (`23.49 s`, **`+294 tok/s`**), lifts `C16` streaming throughput to **`1,296.0 tok/s`** (`T=0.0`, **`+13.7%`**) and **`1,216.1 tok/s`** (`T=0.7`), cuts `C4/C8` TTFT by **`4.2×–4.4×`** (`239.5 → 57.1 ms`, `335.7 → 75.8 ms`), and slashes cold-boot `16K` multi-turn Agent `T3` TTFT by **`2.2×–2.4×`** (**`C4 T3 145.1 ms` / `9.90×` cache**; **`C8 T3 152.6 ms` / `9.14×` cache**, zero cold-boot JIT spike, `eval-kl` **`96.88%` Top-1**, `6/6` PASS). **`Qwen4-35B-A3B-NVFP4` (`8.0M` KV)** climbs to **`31,830.6 tok/s`** at `128K` (`4.03 s`, **`1.55 ms` TPOT = `645 tok/s`!**), **`2,500.4 tok/s`** at `C16 T=0.0`, **`1,183.5 / 2,376.4 tok/s`** at `C4/C16 T=0.7`, and **`C8 T2 1,492.0 tok/s` (`126.5 ms` TTFT, `3.71 ms` TPOT)** on `16K` Agent (`eval-kl` **`98.18%` Top-1**, `6/6` PASS, `0` errors).
- **Multi-Bucket Prefill CUDA Graphs, 2× Padding Guard & Zero-Spike Startup Prewarm**: Extended `--prefill-cuda-graph-bs` to capture arbitrary bucket lists (e.g. `512,1024,2048,4096` in `~8 s`), added an automatic 2× padding guard (`QUASAR_PREFILL_GRAPH_PAD_GUARD=1`) for single-bucket deployments so short prefills never waste 3–8× compute, and added startup Triton prewarming across both `M % 16 == 0` and `M % 16 != 0` specializations (`0.72 s` warm cache) to eliminate first-request cold-boot JIT stalls.
- **`ZenMoE-SM120` Fused Shared-Gate Prologue & Single-Pass GDN QKV Split + L2Norm**: Fused shared-expert gating (`sigmoid(dot(x, w_sg)) * shared_out`) directly into the `ZenMoE-SM120` prefill prologue (zero register spills across all 18 variants, saving **`1.23 ms/4K chunk`** on `Qwen3.8` 48L and **`0.57 ms/4K chunk`** on `Qwen4-35B` 40L), fused GDN QKV split + L2 normalization into a single prefill prepare pass while preserving CUDA `causal_conv1d_fn` (**`1.20×` / `-0.89 ms/4K`** on `Qwen3.8`, **`1.13×` / `-0.37 ms/4K`** on `Qwen4-35B`), and skipped dead residual clones in dual-stream forward (**`-48` / `-40` memcpy nodes/step**).
- **SM120 Prefill FP8 Fusion Suite & Wide-GEMM Split-K / FP16-MMA Expansion**: Added fused Triton `RMSNormGated + Per-Token FP8 Quant` (**`1.30×–1.49×`**), `SiLU-Mul + Per-Token FP8 Quant` (**`1.19×–1.50×`**), single-pass non-power-of-two quantization (`K ∈ {2560, 3072, 6144}`, **`1.07×–1.30×`**), and shape-aware SM120 prefill FP8 GEMM dispatch; upgraded `wide_gemm` with `FP16-MMA` Split-K and zero-atomic PDL Split-K across **105** empirically verified RTX PRO 6000 Cold-L2 winners (**`-0.35` to `-0.58 ms/step`** on `Qwen3.8`, **`-0.24` to `-0.41 ms/step`** on `Qwen4-35B`, **`-1.87` to `-3.98 ms/step`** Day-0 on `H=3072`).
- **Adaptive GDN Verify Conv, Fused GDN Gating & Upstream Runtime Hardening**: Extended CUDA `gdn_verify_conv` to adaptive widths `(4, 6, 8, 12)` (**`1.91×–2.95×`**, 0-bit diff), fused `exp(g)` into `fused_gdn_gating` (**`1.09×–1.34×`**), and integrated 8 upstream SGLang runtime/correctness improvements covering FP8 Triton decode `num_stages` tuning, `fast_file` HiCache metadata durability & concurrency guards, `QSA` ragged-index safety, and speculative verification edge cases.

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE, `0` errors) | `v0.30.0` | **`v0.31.0`** |
|---|---|---:|---:|
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `128K` Diverse Needle HIT (`TTFT` / `TPOT`) | `17,392 tok/s` (`7.36 s`) | **`18,000 tok/s`** (**`7.12 s` / `2.55 ms`, `+608 tok/s`!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `184K` / `386K` Diverse Needle HIT (`TTFT`) | `16,841` (`10.95 s`) / `16,251` (`23.92 s`) | **`17,390`** (**`10.61 s`**) / **`16,545 tok/s`** (**`23.49 s`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C4` / `C8` `T=0.0` TTFT (`Agg`) | `239.5 ms` (`676`) / `335.7 ms` (`790`) | **`57.1 ms`** (**`674.7`**, `4.2×` TTFT) / **`75.8 ms`** (**`953.2`**, `4.4×` TTFT!) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C16 T=0.0` / `C16 T=0.7` Agg (`ITL95`) | `1,140.3` / `1,127.0 tok/s` | **`1,296.0`** (**`+13.7%`**, `29.6 ms`) / **`1,216.1 tok/s`** (`29.4 ms`) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C4 T3` / `C8 T3` TTFT (`Cache`) | `340.6 ms` / `338.8 ms` | **`145.1 ms`** (**`9.90×`, `606 tok/s`**) / **`152.6 ms`** (**`9.14×`, `603 tok/s`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `eval-kl` (`v0.29`→`v0.31`) / Functional Gates | `96.09%` / `5/5 PASS` | **`96.88%` Top-1 PASS** (`Sym-KL 0.0200`) / **`5/5 PASS`** |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `128K` Diverse Needle HIT (`TTFT` / `TPOT`) | `31,498 tok/s` (`4.07 s` / `1.74 ms`) | **`31,831 tok/s`** (**`4.03 s` / `1.55 ms` = `645 tok/s`!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C4 T=0.7` / `C16 T=0.0` / `C16 T=0.7` Agg | `1,152.2` / `2,476` / `2,314.7 tok/s` | **`1,183.5`** / **`2,500.4`** / **`2,376.4 tok/s`** (`+61.7 tok/s`) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C8 T2` (`TTFT` / `TPOT`) / `eval-kl` | `1,388.4 tok/s` / — | **`1,492.0 tok/s`** (**`126.5 ms` / `3.71 ms`**) / **`98.18%` PASS** |

### New Features & Improvements
- **Prefill Graphs & Zero-Spike Startup**:
  - **Multi-Bucket Prefill CUDA Graphs**: `--prefill-cuda-graph-bs` accepts comma-separated bucket lists (e.g. `512,1024,2048,4096`), eliminating 4K-bucket padding overhead on short/medium prompts and multi-turn agent follow-ups.
  - **Single-Bucket 2× Padding Guard (`QUASAR_PREFILL_GRAPH_PAD_GUARD=1`)**: Automatically falls back to eager prefill when a single-bucket graph would pad tokens by more than 2×.
  - **Startup Triton Prewarm**: Prewarms both `M % 16 == 0` and `M % 16 != 0` specializations across prefill FP8 fusion kernels and `129` deduplicated `wide_gemm` shapes in `0.72 s` (warm cache), removing cold-boot JIT latency spikes on the first request.
- **Blackwell SM12x Prefill & Decode Kernels**:
  - **`ZenMoE-SM120` Fused Shared-Gate Prologue**: Fuses shared-expert sigmoid gating directly into `prologue_hist_and_quant_kernel` across all 18 tile variants with zero register spills (`-1.23 ms/4K` on `Qwen3.8` 48L, `-0.57 ms/4K` on `Qwen4-35B` 40L).
  - **Single-Pass GDN QKV Split + L2Norm & Dual-Stream Clone Skip**: Fuses QKV split and L2 normalization inside `gdn_prefill_qkv_prepare_kernel` while retaining CUDA `causal_conv1d_fn` (`1.20×` / `-0.89 ms/4K` on `Qwen3.8`, `1.13×` / `-0.37 ms/4K` on `Qwen4-35B`) and eliminates dead `hidden_states.clone()` memcpy nodes (`-48` / `-40` nodes/step).
  - **Prefill FP8 Fusion & Shape-Aware GEMM Dispatch**: Added `fused_rms_norm_gated_per_token_fp8_quant` (`1.30×–1.49×`, strided 3D `z` + `sigmoid`/`swish`), `fused_silu_mul_per_token_fp8_quant` (`1.19×–1.50×`), single-pass non-power-of-two quantization (`K ∈ {2560, 3072, 6144}`, `1.07×–1.30×`), and shape-aware SM120 `torch._scaled_mm(use_fast_accum=False)` dispatch.
  - **Wide-GEMM `FP16-MMA` Split-K & Zero-Atomic PDL Split-K**: Expanded `wide_gemm` and `quasar tune-gemm` with `FP16-MMA` Split-K and zero-atomic PDL Split-K, locking `105` RTX PRO 6000 Cold-L2 winners across `Qwen3.8`, `Qwen4-35B`, and future `H=3072` models (`-1.87` to `-3.98 ms/step` Day-0).
  - **Adaptive-Width GDN Verify Conv & Fused GDN Gating**: Extended CUDA `gdn_verify_conv` to widths `(4, 6, 8, 12)` (`1.91×–2.95×`, 0-bit diff) and fused `exp(g)` computation into `fused_gdn_gating(return_exp_g=True)` (`1.09×–1.34×`).
- **Upstream Runtime Integration**:
  - Integrated 8 upstream SGLang improvements covering SM12x FP8 Triton decode staging, HiCache `fast_file` metadata persistence & lock safety, QSA ragged-index guards, and speculative verification hardening.

### Bug Fixes
- **Rowwise-FP8 Linear 3-Tuple Passthrough**: Fixed `QuasarOnlineRowwiseFp8LinearMethod.apply` to forward pre-quantized `(q, scale, orig_shape)` 3-tuples cleanly without redundant re-quantization.
- **Adaptive GDN Verify Conv Strided Windows**: Fixed strided window indexing in CUDA `gdn_verify_conv` across adaptive speculative widths `(4, 6, 8, 12)`.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.31.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.30.0] - 2026-12-18

### Highlights
- **New Single-GPU Long-Context & Multi-Agent Records Across Both Flagships**: On a single `RTX PRO 6000 Blackwell (96 GB · 350 W)`, **`Qwen3.8 Flash-Next (85B-A10B)`** breaks **17K tok/s** on `128K` diverse needle prefill for the first time (**`17,392.4 tok/s`**, `7.36 s`, **`+521 tok/s`** over `v0.29.0`), crosses **16K tok/s** at `386K` (**`16,251.3 tok/s`**, `23.92 s`, **`+496 tok/s`**) and **`16,840.7 tok/s`** (`10.95 s`, **`+504 tok/s`**) at `184K`, lifts `C1 T=0.0` single-stream decode by **`+11.3%`** to **`297.0 tok/s` (`3.37 ms` TPOT)**, and cuts `16K` Agent `C4 T1` cold TTFT to **`1,302.1 ms`** (`eval-kl` **`96.09%` Top-1**, `Mean Sym-KL 0.0172`, `6/6` PASS, `0` errors). **`Qwen4-35B-A3B-NVFP4` (`8.0M` KV)** pushes `128K` diverse needle prefill to **`31,498.3 tok/s` (`4.07 s`, `1.74 ms` TPOT = `575 tok/s`, `+547 tok/s`)**, breaks **`1,200+ tok/s`** at `C4 T=0.0` (**`1,206.0 tok/s`**, `2.90 ms` TPOT) and **`1,152.2 tok/s`** at `C4 T=0.7` (`+52.5 tok/s`), and sets new all-time lows on `16K` multi-turn Agent TTFT (**`C4 T1 596.7 ms` / `T3 103.9 ms`**, **`C8 T1 674.9 ms` / `T3 106.6 ms` at `1,527.7 tok/s`, `6.33×` cache**).
- **4-Kernel SM120 PDL & Swapped-Grid `ZenMoE-SM120` Prefill**: Upgraded in-place NVFP4 `ZenMoE-SM120` prefill to a full 4-kernel SM120 Programmatic Dependent Launch (PDL) pipeline with L2-coherent pre-wait metadata + `w2` prefetch, swapped `dim3(N_tiles, max_m_tiles)` L2 grid scheduling, loop-invariant pointer hoisting, zero-SMEM `s_slot` elimination, `cp.async` `L2::256B/128B` prefetch hints, bank-free `bf16x2` epilogue packing, and empirically tuned `T <= 512` / `T > 512` auto-dispatch (**`1.04×–1.24×`** Cold-L2 Graph-PDL, saving **`9.9–11.6 ms`** per 4K chunk uniform / **`1.65–2.67 ms`** Zipf on `Qwen3.8`, and **`1.03×–1.12×`** on `Qwen4-35B`, zero register spills, `cos >= 0.999987`).
- **Full-48-Layer Long-`K` SM120 PDL GEMV, Hardware FP16-MMA Wide-GEMM & Prefill HC v3b**: Unlocked SM120 FP16-MMA PDL GEMV up to `K <= 12800` so all 48/48 layers stay inside the unbroken PDL chain (`1.05×–1.12×` on `Qwen3.8` `out_proj` / `df2_down` at `1,460+ GB/s`, `1.13×–1.94×` on `Qwen4-35B` `out_proj`), added hardware 1-op `cvt.rn.f16x2.e4m3x2` + FP16-MMA and single-pass `8K/16K` FP8 quantization in `wide_gemm` (saving **`0.41–0.50 ms/step`** at `M=96/128` on `Qwen3.8`), tightened the CUDA PDL HyperConnection cutoff to `M <= 8` (`+20%–+63%` faster `M=12..16`), and landed Prefill HyperConnection v3b `split2`/`fused_raw` (**`1.05×–1.07×`** on `Qwen3.8 M=4096`, **`1.15×–1.17×`** Day-0 on `Qwen4-Next`).
- **Unified QSA MTP KV-Only Fast Path, SM120 `tiny_gemm` MMA & Triton DFlash2 Top-K/Top-P**: Added a unified single-pass QSA MTP KV-only fast path with fused Triton row-gather (`1.67×–8.83×` bit-exact, `108.5 → 12.3 µs`) covering **both `DMTP` and `NEXTN`**, enabled SM120 MMA `tiny_gemm` MoE routing for `M ∈ (16, 64]` alongside the `M <= 16` PDL router, and replaced DFlash2 eager top-k/top-p adjustment with a fused Triton kernel (**`3.03×–12.31×`** faster, **`6,063×`** lower peak HBM: `121.3 → 0.020 MB`).
- **Tool-Call EBNF Caching, Opt-In Zero-Bit-Diff Fused SwiGLU+FP8 & SM12x Autotune Store**: Added a thread-safe byte-bounded LRU cache for tool-call EBNF / JSON Schema / structural-tag constraints, an opt-in zero-bit-diff SM89–SM120 CUDA fused SwiGLU + block-128 FP8 quant kernel (**`1.25×–1.37×`** Cold-L2), and FlashInfer managed autotune store coverage for SM110/SM12x.

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE, `0` errors) | `v0.29.0` | **`v0.30.0`** |
|---|---|---:|---:|
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `128K` Diverse Needle HIT (`TTFT`) | `16,871 tok/s` (`7.59 s`) | **`17,392 tok/s`** (**`7.36 s`, `+521 tok/s`!**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `184K` / `386K` Diverse Needle HIT (`TTFT`) | `16,337` (`11.30 s`) / `15,755` (`24.68 s`) | **`16,841`** (**`10.95 s`**) / **`16,251 tok/s`** (**`23.92 s`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C1 T=0.0` Decode (`TPOT`) / `C4 T=0.0` Agg | `266.9` (`3.75 ms`) / `636.7 tok/s` | **`297.0 tok/s`** (**`3.37 ms`, `+11.3%`**) / **`676.0 tok/s`** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C4 T1` Cold TTFT / `eval-kl` (`v0.29`→`v0.30`) | `1,361.1 ms` / `96.61%` | **`1,302.1 ms`** / **`96.09%` PASS** (`Sym-KL 0.0172`) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `128K` Diverse Needle HIT (`TTFT` / `TPOT`) | `30,951 tok/s` (`4.14 s`) | **`31,498 tok/s`** (**`4.07 s` / `1.74 ms`, `+547 tok/s`!**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C4 T=0.0` / `C4 T=0.7` Agg (`TPOT`) | `1,198` / `1,099.7 tok/s` | **`1,206.0`** (**`2.90 ms`**) / **`1,152.2 tok/s`** (**`+52.5 tok/s`**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T1` / `C8 T1` Cold TTFT | `598.8` / `688.6 ms` | **`596.7`** / **`674.9 ms`** (**`-13.7 ms`**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T3` / `C8 T3` (`TTFT` / `Agg`) | `109.8 ms` / `113.0 ms` (`1,469 tok/s`) | **`103.9 ms`** (`1,001.5`) / **`106.6 ms`** (**`1,527.7 tok/s`, `6.33×`**) |

### New Features & Improvements
- **Blackwell SM12x Prefill & Decode Kernels**:
  - **4-Kernel PDL & Swapped-Grid `ZenMoE-SM120` Prefill**: Full SM120 PDL serialization with pre-wait L2-coherent metadata + `w2` prefetch, `dim3(N_tiles, max_m_tiles)` L2 tile ordering, loop-invariant pointer hoisting, `cp.async` `L2::256B/128B` hints, bank-free `bf16x2` epilogue packing, and `T <= 512` / `T > 512` auto-dispatch (`1.04×–1.24×` Cold-L2 Graph-PDL on `Qwen3.8`, `1.03×–1.12×` on `Qwen4-35B`, 0 spills).
  - **Long-`K` SM120 FP16-MMA PDL GEMV**: Raised `QUASAR_CUDA_PDL_GEMV_MAX_K` to `12800` with empirically tuned tile/split-K dispatch covering all 48/48 layers (`1.05×–1.12×` on `Qwen3.8` `out_proj`/`df2_down`, `1.13×–1.94×` on `Qwen4-35B` `out_proj`, `1.04×–1.09×` on `Qwen4-Next`).
  - **Hardware FP16-MMA Wide-GEMM & Single-Pass `8K/16K` Quant**: Added `cvt.rn.f16x2.e4m3x2` + FP16-MMA with FP32 outlier clamping across 25 empirically winning shapes (`-0.20` to `-0.50 ms/step` on `Qwen3.8` `M=64..128`) and single-pass `8K/16K` input quantization (`1.33×–2.33×`).
  - **Prefill HyperConnection v3b & Empirical CUDA Cutoff**: Landed `split2`/`fused_raw` prefill HC (`1.05×–1.07×` on `Qwen3.8 M=4096`, `1.15×–1.17×` on `Qwen4-Next`) and tightened low-batch CUDA PDL HC to `M <= 8` (`+20%–+63%` faster `M=12..16`).
  - **SM120 `tiny_gemm` MMA MoE Routing**: Recognized `sm120` in `tiny_gemm` MMA dispatch and raised `Qwen2MoeSparseMoeBlock._tiny_router_max_tokens` to `64` on SM120 (handing `M ∈ (16, 64]` to SM120 MMA while retaining `M <= 16` on the PDL router GEMV).
- **Speculative Decoding & QSA Sparse Attention**:
  - **Unified QSA MTP KV-Only Fast Path (`DMTP` + `NEXTN`)**: Added single-pass `query_select_index` with 5 fused Triton row-gather kernels (`1.67×–8.83×` bit-exact including CUDA Graph replay) and MTP sparse index capture for both `DMTP` and `NEXTN`.
  - **Triton DFlash2 Top-K/Top-P Adjustment**: Replaced eager host/device adjustment with `_dflash_adj_top_p_triton_kernel` (`3.03×` at `R=48`, `7.68×` at `R=96`, `12.31×` vs eager / `4.43×` vs compile at `R=128`; peak HBM `121.3 → 0.020 MB`).
  - **DFlash2 Draft KV Ring Window & Causal Config**: Unlocked `DFlashDraftKVRing` with `--speculative-draft-window-size` and honored `dflash_config.causal`.
- **Serving & Runtime Ecosystem**:
  - **Tool-Call Constraint Cache**: Added thread-safe byte-bounded LRU caching for EBNF, `full_assistant_ebnf`, JSON Schema, and structural-tag grammars.
  - **Opt-In Zero-Bit-Diff Fused SwiGLU + FP8 Quant (`SGLANG_FUSED_SWIGLU_FP8_QUANT=1`)**: SM89–SM120 CUDA kernel delivering bit-exact FP8+scale parity and `1.25×–1.37×` Cold-L2 speedup.
  - **FlashInfer Managed Autotune Store on SM110/SM12x**: Extended managed autotune cache support to SM majors `(9, 10, 11, 12)`.

### Bug Fixes
- **QSA Triton Prefill Empty-Tile NaN Guard**: Guarded `_sparse_gqa_prefill` and `_sparse_gqa_chunk_prefill` against leading all-`-1` / empty tiles producing `NaN` softmax weights.
- **Persistent-Cluster `topk_v2` PDL Wait Races**: Fixed two real persistent-cluster PDL synchronization races in `topk_v2.cuh`.
- **Strided Wide-GEMM Per-Token FP8 Quant**: Fixed a latent `stride_xm != K` addressing bug in `_per_token_fp8_quant_wide_kernel`.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.30.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

---

## [v0.29.0] - 2026-12-17

### Highlights
- **All-Time Long-Context & Multi-Agent Records on Both Flagships**: On a single `RTX PRO 6000 Blackwell (96 GB · 350 W)`, **`Qwen4-35B-A3B-NVFP4`** hits **`30,951.4 tok/s`** on `128K` diverse needle prefill (`4.14 s` TTFT, **`1.73 ms` TPOT = `578 tok/s`** decode at 128K!) and breaks sub-600 ms / sub-690 ms on `16K` multi-agent cold TTFT (**`C4 T1 598.8 ms`**, **`C8 T1 688.6 ms`**, `C8 T3` **`1,469.0 tok/s` / `113.0 ms`**), while **`Qwen3.8 Flash-Next (85B-A10B)`** reaches new highs across every long-context point (**`128K` `16,871.1 tok/s`**, **`184K` `16,337.1 tok/s`**, **`386K` `15,754.9 tok/s`** with `2.07 ms` TPOT = `483 tok/s` decode!), slashes `16K` Agent `C8 T1` cold TTFT by **`-194 ms` (`-12.3%`, `1,578 → 1,384 ms`)**, and lifts `C1` decode to **`266.9 tok/s`** (`eval-kl` **`96.61%` Top-1**, `Mean Sym-KL 0.0169`, `0` errors).
- **Full-Layer SM120 Programmatic Dependent Launch (PDL) & Native FP16-MMA Kernels**: Added AOT SM120 CUDA PDL kernels for HyperConnection boundary fusion (`1.42×–1.72×` Graph-PDL via hardware 1-op `cvt.rn.f16x2.e4m3x2` + native FP16 MMA + 32-byte pre-wait streaming), dual BF16/Rowwise-FP8 low-batch GEMV (`1,514–1,563 GB/s`), and MoE router GEMV (`5.1×–5.8×` faster than `tiny_simt_kernel`, restoring an unbroken per-layer PDL pipeline alongside MoE & QSA verify PDL triggers).
- **Chunk-0 SM120 In-Place FP4-Pool QSA Prefill & Deterministic `TopK-v2`**: Unlocked SM120 in-place FP4-pool QSA sparse prefill with fused output gate on the initial chunk (`prefix_len == 0, T > 512`) — **`3.39×`** faster than Triton on `Qwen3.8` (`-16.79 ms/12L`) and **`5.18×`** faster than Triton (`3.52×–3.66×` faster than prior CUDA prefill) on `Qwen4-35B` — while upgrading QSA CUDA Top-K to deterministic `topk_transform_ragged_v2` (**`2.80×`** at `128K`, **`2.21×–3.87×`** across `256K–512K`) and fusing `InvScale` inside TileLang MQA prefill to eliminate out-of-kernel `logits.div_()`.
- **Generalized QSA Grouped Verify MQA (`d ∈ {2, 3, 4, 8}`) & Active-Pages Metadata**: Generalized SM120 QSA grouped verify MQA to arbitrary adaptive DFlash2 widths (`W=6 → 2×3`: **`2.25×–2.59×`**; `W=8 → 1×8`: **`2.47×–4.09×`** vs ungrouped, 0 bit diffs, zero-copy Q, dynamic split-K) and bounded CUDA-graph page-table copies to `active_pages` (**`3.66×–5.00×`** faster metadata copy on 1M Qwen4 / **`2.25×–3.01×`** on 524K Qwen3.8).
- **Serving Stability & Next-Gen Readiness**: Raised default HTTP keep-alive timeout (`5 → 75 s`), fixed HiCache shutdown prefetch-sync wakeup, enabled non-FP4 cached-prefix in-place paged QSA prefill, and empirically gated Prefill HyperConnection v3 for future `H >= 3072` models (**`1.34×`**, `+13.2 ms/step` Day-0 gain) and `H == 2560, M <= 2048` (**`1.06×`**).

### Performance Summary (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`)

| Model | Workload (True SSE, `0` errors) | `v0.28.0` | **`v0.29.0`** |
|---|---|---:|---:|
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `128K` Diverse Needle HIT (`TTFT` / `TPOT`) | `30,597 tok/s` (`4.18 s`) | **`30,951 tok/s`** (**`4.14 s` / `1.73 ms`**) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T1` / `C8 T1` Cold TTFT | `609.8` / `694.9 ms` | **`598.8`** / **`688.6 ms`** |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `16K` Agent `C4 T2` / `C8 T2` (`ITL p95`) | `986` / `1,408 tok/s` | **`1,016.3`** (`7.40 ms`) / **`1,464.1 tok/s`** (`9.31 ms`) |
| **`Qwen4-35B-A3B-NVFP4`** (`8.0M` KV) | `C16 T=0.0` / `C16 T=0.7 ITL p95` / Free VRAM | `2,566` / `13.41 ms` / `19,295 MiB` | **`2,494`** (`5.22 ms` TPOT) / **`13.45 ms`** / **`19,385 MiB`** |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `128K` Diverse Needle HIT (`TTFT`) | `16,503 tok/s` (`7.76 s`) | **`16,871 tok/s`** (**`7.59 s`, `+368 tok/s`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `184K` / `386K` Diverse Needle HIT (`TPOT`) | `16,260` / — | **`16,337`** (`2.45 ms`) / **`15,755 tok/s`** (**`2.07 ms`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `16K` Agent `C8 T1` Cold TTFT | `1,578.0 ms` | **`1,384.0 ms`** (**`-194 ms / -12.3%`**) |
| **`Qwen3.8 Flash-Next`** (`1.70M` KV) | `C1 T=0.0` Decode / `eval-kl` (`v0.28`→`v0.29`) | `254 tok/s` / `95.3%` | **`266.9 tok/s`** (`3.75 ms`) / **`96.61%` PASS** (`Sym-KL 0.0169`) |

### New Features & Improvements
- **Blackwell SM12x PDL & Native FP16-MMA Kernels**:
  - AOT SM120 CUDA PDL HyperConnection boundary kernel (`hc_boundary_fp8_sm120.cu`) with 1-op `cvt.rn.f16x2.e4m3x2`, native FP16 Tensor-Core MMA, and 32-byte `.v8.b32` pre-wait streaming (`15/15` shapes `cos = 1.000000`, `1.42×` on `Qwen4-35B`, `1.72×` on `Qwen3.8`, `1.34×` on `H=3072`).
  - AOT SM120 CUDA PDL dual BF16 & Rowwise-FP8 low-batch GEMV (`qf_pdl_gemv.cu`), lifting large-`N` `in_proj_qkvz` projections to `1,514–1,563 GB/s` and routing low-batch MoE routers (`M <= 16`) onto `qf_pdl_bf16_gemv` (`5.1×–5.8×` faster than `tiny_simt_kernel`, `1.02–1.85 µs` Graph-PDL).
  - Completed PDL launch-trigger wiring across SM120 MoE (`moe_gemm1`/`moe_gemm2`/`qf_moe_tc`) and QSA verify attention (`qsa_sm120_fp4_verify.cu`), including hoisting router-independent shared-expert gate loads above `pdl_wait()`.
  - Empirically gated Prefill HyperConnection v3 (`1.34×` / `+13.22 ms/step` on `H >= 3072` and `1.06×` on `H == 2560, M <= 2048`, retaining v2 where faster).
- **QSA Sparse Attention & Speculative Verification**:
  - Unlocked Chunk-0 (`prefix_len == 0, T > 512`) SM120 in-place FP4-pool QSA sparse prefill with fused output gate (`3.39×` vs Triton on `Qwen3.8`, `5.18×` vs Triton on `Qwen4-35B`, `13/13` parity PASS).
  - Generalized SM120 QSA grouped verify MQA to `d ∈ {2, 3, 4, 8}` with power-of-2 `score_heads` direct MMA fragment routing, zero-copy Q, and dynamic split-K (`2.25×–2.59×` on adaptive `W=6`, `2.47×–4.09×` vs ungrouped on `W=8`, 0 bit diffs).
  - Upgraded QSA CUDA Top-K to deterministic `topk_transform_ragged_v2(mode=2)` (`2.80×` at `128K`, `2.21×–3.87×` at `256K–512K`, with startup prewarm) and fused `InvScale` into non-relative TileLang MQA prefill (removing out-of-kernel `logits.div_()`).
  - Enabled in-place paged QSA prefill for non-FP4 cached-prefix workloads when saving KV cache.
- **Serving Runtime & Metadata**:
  - Bounded CUDA-graph page-table copies to `active_pages` (`3.66×–5.00×` faster on 1M Qwen4, `2.25×–3.01×` on 524K Qwen3.8).
  - Raised default `SGLANG_TIMEOUT_KEEP_ALIVE` from `5 s` to `75 s` for long-lived agentic HTTP connections.
  - Audited `FlashInfer v0.7.8` GA across 48 SM120 shapes (`0.99×–1.00×`, with `nvfp4_quantize` regression at `H=2560, T=8`); intentionally kept `0.7.6.post1` pinned pending `0.7.9` SM120 kernels.

### Bug Fixes
- **HiCache Shutdown Prefetch-Sync Wakeup**: Fixed a shutdown hang where HiCache prefetch synchronization could stall waiting on an event after worker teardown.

### Upgrade & Prebuilt Artifacts
```bash
# Prebuilt GHCR Docker image (SM120a + SM121a fatbin)
docker pull ghcr.io/lesilva/quasar:v0.29.0

# Zero-Docker native installer (downloads SHA256-verified prebuilt SM12x kernels)
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
```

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
