# Running DeepSeek-V4.1-Flash (552B / 16B Active) on 1× RTX PRO 6000 Blackwell (96 GB)

This document details Quasar's single-GPU memory architecture, Direct-NVMe Engram streaming engine, expert placement planner, and CLI tooling for serving **DeepSeek-V4.1-Flash** (`41f`, **552B total / 16B active parameters**, up to **1M context**) on **one NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7)** paired with **64–256 GB Host RAM** and a PCIe Gen4/Gen5 NVMe SSD.

---

## 1. Why a 552B Model Fits on a Single 96 GB GPU

At first glance, a 552B-parameter checkpoint looks far beyond a single 96 GB accelerator. DeepSeek-V4.1-Flash breaks down cleanly into three distinct memory tiers with very different access patterns:

1. **Engram / Per-Layer Embedding (PLE) Table (`150.2 GiB`, ~145B parameters)**:
   - Accessed sparsely by token ID (one narrow row gather per token), not dense matrix multiplication.
   - Streaming directly from NVMe (`--ple-io direct`) keeps **0.0 GiB in VRAM** and **0.0 GiB mandatory Host RAM**, backed by an optional bounded LRU hot-row cache (e.g. `4–16 GiB` in Host RAM) that absorbs Zipfian vocabulary locality.
2. **GPU-Resident Dense Trunk + Speculative Drafter (`~16.4 GiB`, ~12B parameters)**:
   - MLA/DSA attention projections, shared experts, layer norms, and `lm_head` stay resident on GPU in MXFP8/BF16 (`14.50 GiB`).
   - The `Q8_0` DSpark speculative drafter (`1.80 GiB`), the `63 MiB` GPU-resident DSpark Markov transition table, and the 2-slot temporary forecast prefetch ring (`0.63–0.95 GiB`) stay permanently resident in GDDR7.
3. **Routed MoE Experts (`~395B parameters`) in `1.75–2.65 bpw`**:
   - Quantized via ultra-low-bit vector/trellis codecs (**TrellisMX**, **PRQ**, or **BVT v4**), the 395B routed experts shrink to `80.5–121.9 GiB`.
   - After reserving the GPU-resident trunk, compressed MLA KV pool (`10.0 GiB` at 128K context, holding `~430K` NVFP4-latent tokens), CUDA runtime/graphs (`4.20 GiB`), and a mandatory **`>= 2.0 GiB` free VRAM safety floor**, **~62.5–62.8 GiB of VRAM** remains for **hot resident routed experts** (`51%–78%` GPU-resident).
   - Only the remaining cold experts (`17.7–59.4 GiB`) spill to Host RAM and stream on demand across PCIe Gen5 into the 2-slot forecast prefetch ring.

---

## 2. Exact VRAM & Host-RAM Placement Tables

### 2.1 Single-Card 96 GB VRAM Partition (128K Context, `--ple-io direct`)

| Component | `1.75 bpw` (Compact) | `2.25 bpw` (Balanced) | `2.65 bpw` (High-Fidelity) | Placement Tier |
|---|---:|---:|---:|---|
| Engram / PLE Lookup Table (`150.2 GiB`) | `0.00 GiB` | `0.00 GiB` | `0.00 GiB` | Direct NVMe (`pread` / `O_DIRECT`) |
| MLA/DSA Trunk + Shared Experts + `lm_head` (MXFP8/BF16) | `14.50 GiB` | `14.50 GiB` | `14.50 GiB` | GPU Resident |
| `Q8_0` DSpark Speculative Drafter | `1.80 GiB` | `1.80 GiB` | `1.80 GiB` | GPU Resident |
| GPU-Resident DSpark Markov Table | `0.06 GiB` (`63 MiB`) | `0.06 GiB` (`63 MiB`) | `0.06 GiB` (`63 MiB`) | GPU Resident |
| 2-Slot Forecast Prefetch Ring (`60L × 2` slots) | `0.63 GiB` | `0.81 GiB` | `0.95 GiB` | GPU Resident (Scratch Ring) |
| MLA Compressed KV Pool (`~430K` NVFP4-latent tokens) | `10.00 GiB` | `10.00 GiB` | `10.00 GiB` | GPU Resident |
| CUDA Context, Graphs & Activation Workspace | `4.20 GiB` | `4.20 GiB` | `4.20 GiB` | GPU Resident |
| **Hot Resident Routed Experts** | **`62.81 GiB` (`78.0%`)** | **`62.63 GiB` (`60.5%`)** | **`62.49 GiB` (`51.3%`)** | **GPU Resident** |
| **Mandatory Free VRAM Safety Floor** | **`2.00 GiB`** | **`2.00 GiB`** | **`2.00 GiB`** | **Free Headroom** |
| **Total Routed Experts (395B)** | `80.47 GiB` | `103.46 GiB` | `121.85 GiB` | GPU + Host RAM |
| **Spilled Cold Routed Experts** | **`17.66 GiB`** | **`40.83 GiB`** | **`59.36 GiB`** | **Host RAM** |

> **1M Context Headroom**: Because MLA compresses KV cache to `24.375 KiB/token` (`512d` NVFP4 latent + `64d` FP8 RoPE + `64d` FP8 DSA indexer across 60 layers), a full **1,048,576-token** context uses `26.8 GiB` of KV pool on 1× 96 GB, leaving `~45.8 GiB` (`~44%`) of hot experts in VRAM and `~57.6 GiB` cold experts in Host RAM — still fitting on a **128 GB Host RAM** workstation.

### 2.2 Host-RAM Feasibility Matrix (`1× 96 GB GPU`, `128K Context`, `--ple-io direct`)

Includes `12.0 GiB` OS/runtime reserve + spilled cold experts + optional auto-sized Engram LRU hot-row cache (`0.0 GiB` mandatory Engram RAM):

| Quantization | `64 GB` Host RAM | `128 GB` Host RAM | `192 GB` Host RAM | `256 GB` Host RAM |
|---|---|---|---|---|
| **`1.75 bpw`** (`17.7 GiB` cold) | **FIT** (`29.7 GiB` mandatory, `4.0 GiB` hot cache) | **FIT** (`29.7 GiB` mandatory, `14.8 GiB` hot cache) | **FIT** (`29.7 GiB` mandatory, `16.0 GiB` hot cache) | **FIT** (`29.7 GiB` mandatory, `16.0 GiB` hot cache) |
| **`2.25 bpw`** (`40.8 GiB` cold) | **FIT** (tight: `52.8 GiB` mandatory, `4.0 GiB` hot cache) | **FIT** (`52.8 GiB` mandatory, `11.3 GiB` hot cache) | **FIT** (`52.8 GiB` mandatory, `16.0 GiB` hot cache) | **FIT** (`52.8 GiB` mandatory, `16.0 GiB` hot cache) |
| **`2.65 bpw`** (`59.4 GiB` cold) | **NO** (`71.4 GiB` mandatory — use `2.25` or `1.75 bpw`) | **FIT** (`71.4 GiB` mandatory, `8.5 GiB` hot cache) | **FIT** (`71.4 GiB` mandatory, `16.0 GiB` hot cache) | **FIT** (`71.4 GiB` mandatory, `16.0 GiB` hot cache) |

By contrast, pinning the entire `150.2 GiB` Engram table in RAM (`--ple-io pinned`) requires `>= 222 GiB` of Host RAM at `2.65 bpw`, making `--ple-io direct` essential on 64–192 GB workstations.

---

## 3. Core Architectural Building Blocks

All planning and streaming primitives live in [`quasar/runtime/deepseek41_offload.py`](../quasar/runtime/deepseek41_offload.py):

### 3.1 Direct-NVMe Engram Streamer (`DirectNvmeEngramReader` & `qf_pread_engram_direct_into_pinned`)

- **Zero mandatory RAM / VRAM**: Opens flat `.engram.bin` / `.ple.bin` tables with `os.O_RDONLY`, optionally enabling page-aligned `O_DIRECT` reads to bypass the Linux page cache and prevent double-buffering pressure on Host RAM, with transparent fallback to standard `os.pread` on filesystems that reject `O_DIRECT`.
- **C++ zero-copy `O_DIRECT` gather (`qf_pread_engram_direct_into_pinned`)**: When the AOT `qfuse_ext` extension is built, `DirectNvmeEngramReader` can gather scattered or coalesced Engram rows directly from NVMe into a caller-provided CUDA-pinned destination tensor using page-aligned `O_DIRECT` I/O (`qf_pread_engram_direct_into_pinned`) with the Python GIL released, eliminating intermediate page-cache double-buffering and extra CPU memcpy hops; falls back cleanly to `qfuse_ext.qf_pread_ranges_parallel` and multi-threaded `os.pread` when `O_DIRECT` is unavailable.
- **Extent coalescing & batch deduplication**: Repeated token IDs within a micro-batch are deduplicated before disk access, and contiguous missed row IDs are coalesced into sequential NVMe reads.
- **Bounded LRU hot-row cache**: Thread-safe `OrderedDict` cache capped by `max_cache_bytes` keeps frequent vocabulary rows in RAM while returning a single contiguous pinned/CPU `torch.Tensor` ready for `non_blocking=True` H2D copy.

### 3.2 GPU-Resident DSpark Markov Table (`63 MiB`)

- Follows the Hyperflare `#695` design: pinning the compact `63 MiB` DSpark transition table directly in GDDR7 eliminates host round-trips during speculative drafting, keeping draft-step latency sub-millisecond while consuming `< 0.07%` of a 96 GB card.

### 3.3 2-Slot Temporary Forecast Prefetch Ring (`DirectOneShadowSlotManager` & `AsyncShadowSlotStreamer`)

- Follows the Hyperflare `#934` pattern for cold MoE experts:
  - Maintains two temporary shadow slots per MoE layer (`slot_expert_id[2]`) with monotonic LRU generation counters (`slot_generation[2]`).
  - **Hot expert protection**: Hot resident and shared experts are tracked separately and are **never evicted** by speculative forecast prefetches.
  - **Single PCIe crossing guarantee**: A cold expert prefetched during forecast (`prefetch_forecast(expert_id)`) lands in the LRU shadow slot (1 PCIe H2D transfer); when the layer executes (`resolve_for_execute(expert_id)`), it hits the shadow slot with **0 additional PCIe transfers**.
  - **Zero GPU-host sync in hot path**: Slot lookup, LRU eviction, and promotion threshold bookkeeping (`commit_promotion`) execute purely on host-side O(1) metadata without stalling CUDA streams.
- **PCIe Gen5 Layer-Ahead H2D Overlap (`AsyncShadowSlotStreamer`)**: Wraps `DirectOneShadowSlotManager` with a dedicated non-blocking CUDA H2D copy stream and per-slot CUDA events so predicted cold experts for layer `L + 1` stream from pinned Host RAM into the 2-slot GDDR7 shadow ring in parallel with compute on layer `L`. On execution, the compute stream synchronizes only on the target slot's event (`wait_event`) rather than stalling the host CPU, hiding PCIe Gen5 transfer latency behind MLA/shared-expert compute.

### 3.4 SM120 Native Low-Bit MoE Decode, `deepseek_v4` CUTLASS Routing & Packed NVFP4 PLE

Quasar pairs the single-96 GB placement runtime with concrete SM120 silicon kernels and SGLang runtime patches:

1. **2.25 bpw SM120 Codebook Decode Prototype (`qf_moe_trellis2b_decode_sm120`)**:
   - Native SM120 CUDA decode kernel prototype for `2.25 bpw` trellis/codebook-quantized routed MoE experts (`~103.5 GiB` total for 395B routed experts, fitting `60.5%` hot experts directly in 96 GB GDDR7 alongside 128K MLA KV cache).
   - Unpacks compact codebook indices and per-group scales on the fly inside registers/shared memory during decode GEMV, avoiding intermediate FP16/BF16 expert weight materialization in VRAM.
2. **SM120/SM121 `deepseek_v4` Hybrid NVFP4 MoE Routing (`patches/sglang/0071`)**:
   - Ports upstream SGLang `#56604` (`arg_groups/model_overrides/deepseek_v4.py`, `arg_groups/moe_hook.py`): when `--moe-runner-backend auto` is used with hybrid FP8+NVFP4 `deepseek_v4` checkpoints (`nvfp4_moe_meta` present), SGLang now routes cleanly to `flashinfer_cutlass` on SM110/SM120/SM121 (RTX PRO 6000, RTX 5090, DGX Spark) instead of failing in `TrtllmGenBatchedGemmRunner` on SM100-only cubins, while preserving `flashinfer_trtllm_routed` on SM100 and respecting explicit `--moe-runner-backend` overrides.
   - Updates `moe_hook.py` so `flashinfer_cutlass` accepts `quantization="fp8"` on non-SM100 CUDA GPUs whenever `nvfp4_moe_meta` is present.
3. **Packed NVFP4 PLE (`ngram_embedding`) & `--hicache-mamba-size` (`patches/sglang/0071`)**:
   - Ports upstream SGLang `#63253`: supports packed NVFP4 PLE tables (`uint8` E2M1 weights + per-block-16 `float8_e4m3fn` scales + scalar FP32 `weight_scale_2`, ~2× smaller than FP8 PLE) via branchless fused Triton kernels (`nvfp4_embedding_lookup` and `nvfp4_embedding_gather_pinned`) across GPU-resident, pinned-host, and file-backed offload modes while keeping 100% compatibility with FP8 PLE warm-boot caches.
   - Ports upstream SGLang `#50956`: adds `--hicache-mamba-size` for independent host Mamba-state pool sizing on hybrid models.
4. **Remaining Production Milestones**:
   - End-to-end checkpoint conversion & multi-token prefill/verify kernels for full `1.75–2.65 bpw` TrellisMX / PRQ / BVT v4 weights.
   - Multi-request `io_uring` / GPUDirect Storage fast path behind `DirectNvmeEngramReader` for high-concurrency Engram streaming.

---

## 4. Usage & Verification Commands

### Inspect Single-Card Feasibility via `quasar doctor`

```bash
# Detect local GPU VRAM + Host RAM and print the DeepSeek-V4.1-Flash feasibility plan
quasar doctor --plan-41f

# Simulate 1x RTX PRO 6000 (96 GB) with 128 GB Host RAM at 2.25 bpw
quasar doctor --gpu-tier 96g --plan-41f --host-ram-gb 128 --bpw 2.25

# Check 64 GB Host RAM workstation sizing
quasar doctor --gpu-tier 96g --plan-41f --host-ram-gb 64
```

### Run the Built-In Placement Matrix & Unit Self-Tests

```bash
python3 -m quasar.runtime.deepseek41_offload
```

This prints the full `1.75 / 2.25 / 2.65 bpw` × `64 / 128 / 192 / 256 GB` Host RAM placement table and verifies:
- `DeepSeek41PlacementPlan` VRAM safety floor (`>= 2.0 GiB`), residency ratios, and Host-RAM feasibility across 128K and 1M context.
- `DirectNvmeEngramReader` coalesced `pread`, batch deduplication, bounded LRU cache eviction, thread safety, and `O_DIRECT` fallback on a temporary `.engram.bin` table.
- `DirectOneShadowSlotManager` 2-slot LRU behavior, single PCIe crossing on forecast-then-execute, hot-expert protection, and promotion-to-shared-slot decisions.

### Enable Direct-NVMe PLE/Engram I/O on `quasar serve` / `quasar run`

```bash
quasar serve --profile deepseek-flash --model-path /models/deepseek-v4.1-flash --ple-io direct --dry-run
```

Passing `--ple-io direct` exports `QUASAR_PLE_IO=direct` and wires `--ple-offload-backend file` when PLE offload is active, while omitting `--ple-io` preserves existing default behavior with 100% backward compatibility.
