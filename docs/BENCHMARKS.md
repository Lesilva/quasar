# Quasar Community Hardware Benchmark Leaderboard

Real, reproducible, gate-verified throughput and long-context needle benchmarks across NVIDIA Blackwell SM12x and multi-GPU hardware.

Every entry requires **0 runtime errors** and a passing `quasar bench` run (`5/5` functional/VL/Anthropic gates + needle HITs).

---

## Verified Four-Way Head-to-Head (`Quasar v0.26.0` vs Latest `Basalt main` vs Latest `SGLang main`, `2026-12-14/15`)

**Methodology**: Identical `1× NVIDIA RTX PRO 6000 Blackwell 96 GB · 350 W` · `Qwen4-35B-A3B-NVFP4` (`127.0.0.1:30000`, True SSE). Every engine ran its latest `2026-12-14/15` build across three identical suites (`5/5` Functional/VL/Anthropic gates + `C1–C16` `T=0.0`/`T=0.7` concurrency sweeps + `128K` diverse needle + deterministic 3-prompt `C1` + `16K` 3-turn shared-prefix coding agent `T1 Cold → T2 Tool → T3 Patch`, `0` errors across all four arms):
- **Quasar `v0.26.0`** (`77/77` sequential patches): `qwen4-35b-8m` (`8.00M` GPU NVFP4 KV, **`19.51 GB` free VRAM**, `108 s` warm boot), Adaptive DFlash2 (`4,6,8`) + `0.18 GB` Ring + `96K` FR-Spec + `--enable-mixed-chunk` + `--session-pin-ttl 300` + `0066–0068` PLE/QSA fusion + `0076` single-call CUDA top-p verify + `0077` Prefill HC 3→1 boundary fusion (`1.36×–1.40×`).
- **Basalt `main` (`fc94700`, `2026-12-15`, `v0.7.3+` compiled SM120a)**: `--max-context 1048576 --max-running 16 --ple-io ram --vision dynamic` (DFlash2 `spec=8` + default `--kv-pool`), tested with both `--kv nvfp4` (elastic ceiling `13.27M`, `1.4 s` API / `14.5 s` first req) and `--kv int8` (elastic ceiling `7.92M`, `1.4 s` API / `13.4 s` first req).
- **Upstream SGLang `main` (`lmsysorg/sglang:nightly-dev-cu13-20261214-42783e2d`)**: Official RTX PRO 6000 cookbook (`fp8_e4m3` KV `3.78M` tokens, `3.7 GB` free VRAM, `NEXTN` 3-step, `mem_fraction=0.9`, `chunk=8192`, `qwen3`/`qwen4` parsers, `149 s` boot).

### A. Concurrency Sweep, Deterministic `C1` & `128K` Long Context (`max_tokens=256`, True SSE)

| Metric (`Qwen4-35B-A3B-NVFP4`, `5/5` PASS on all 4 arms) | Upstream SGLang `main` (`42783e2d`) | Basalt `main` `fc94700` (`--kv nvfp4`) | Basalt `main` `fc94700` (`--kv int8`) | **Quasar `v0.26.0`** (`8.0M` NVFP4 + `0076/0077`) | Quasar vs Basalt (Best) | Quasar vs Upstream SGLang |
|---|---:|---:|---:|---:|---|---|
| **GPU KV Pool / Ready Free VRAM** | `3.78M` (`fp8`) / `3.7 GB` | `13.27M` elastic (RAM PLE) | `7.92M` elastic (RAM PLE) | **`8.00M` (`nvfp4`) / `19.5 GB`** | GPU PLE + native HF | **`2.12×` KV · `5.3×` free VRAM** |
| **Deterministic C1 3-Prompt Avg** (`prose`/`code`/`json`) | `265.6` (`213`/`276`/`307`) | `763.9` (`470`/`729`/`1,093`) | **`817.1`** (`500`/`921`/`1,031`) | `653.1` (`377`/`622`/`961`) | Basalt `+25.1%` | **`2.46×`** |
| **C4 `T=0.0`** Agg (`TTFT` / `TPOT` / `ITL95`) | `675.1` (`77.7` / `5.41` / `12.7 ms`) | `1,013.2` (`143.9` / `3.22` / `8.5 ms`) | `1,027.4` (`143.8` / `3.23` / `8.2 ms`) | **`1,198.4`** (**`67.8`** / **`2.96`** / **`7.40 ms`**) | **`+16.6%` Agg · `2.12×` TTFT** | **`+77.5%` Agg** |
| **C8 `T=0.0`** Agg (`TTFT` / `TPOT` / `ITL95`) | `1,037.0` (**`68.3`** / `7.07` / `16.2 ms`) | `1,370.0` (`243.6` / `4.39` / `11.2 ms`) | `1,379.5` (`257.7` / `4.54` / `11.1 ms`) | **`1,755.0`** (`89.3` / **`3.94`** / **`9.84 ms`**) | **`+27.2%` Agg · `2.73×` TTFT** | **`+69.2%` Agg** |
| **C16 `T=0.0`** Agg (`TTFT` / `TPOT` / `ITL95`) | `1,479.7` (`294.6` / `9.37` / `19.9 ms`) | `1,911.7` (`472.5` / `5.95` / **`14.7 ms`**) | `1,885.6` (`487.3` / `6.22` / `14.9 ms`) | **`2,618.7`** (**`139.2`** / **`5.29`** / `15.5 ms`) | **`+37.0%` Agg · `3.39×` TTFT** | **`+77.0%` Agg · `2.12×` TTFT** |
| **C4 `T=0.7`** Agg (`TTFT` / `TPOT` / `ITL95`) | `618.8` (**`37.4`** / `5.75` / `12.9 ms`) | `965.7` (`141.4` / `3.58` / `8.1 ms`) | `972.6` (`136.1` / `3.55` / `8.0 ms`) | **`1,033.3`** (`68.2` / **`3.27`** / **`7.54 ms`**) | **`+6.2%` Agg · `2.00×` TTFT** | **`+67.0%` Agg** |
| **C8 `T=0.7`** Agg (`TTFT` / `TPOT` / `ITL95`) | `999.5` (**`67.9`** / `7.40` / `16.4 ms`) | `1,348.9` (`242.1` / `4.62` / `11.4 ms`) | `1,310.1` (`257.2` / `4.60` / `11.3 ms`) | **`1,670.5`** (`116.1` / **`4.13`** / **`10.6 ms`**) | **`+23.8%` Agg · `2.09×` TTFT** | **`+67.1%` Agg** |
| **C16 `T=0.7`** Agg (`TTFT` / `TPOT` / `ITL95`) | `1,585.5` (**`92.0`** / `9.04` / `20.4 ms`) | `1,821.0` (`485.4` / `6.44` / `14.7 ms`) | `1,854.0` (`489.4` / `6.21` / `14.7 ms`) | **`2,523.2`** (`131.8` / **`5.37`** / **`13.1 ms`**) | **`+36.1%` Agg · `3.68×` TTFT** | **`+59.1%` Agg** |
| **128K Diverse Needle HIT** (`TTFT` / `TPOT`) | `8,235` (`15.55 s` / `4.01 ms`) | **`32,425`** (**`3.95 s`** / **`1.54 ms`**) | `29,397` (`4.36 s` / `1.92 ms`) | `29,433` (`4.35 s` / `2.23 ms`) | Basalt `nvfp4` `+10.2%` (ties `int8`) | **`3.57×` Prefill** |

### B. 16K Multi-Turn Shared-Prefix Coding Agent (`~19K` prefix · 3 turns · `max_tokens=128` · `T=0.0`)

| Multi-Agent Turn (`Qwen4-35B-A3B-NVFP4`) | Upstream SGLang `main` (`42783e2d`) | Basalt `main` `fc94700` (`--kv nvfp4`) | Basalt `main` `fc94700` (`--kv int8`) | **Quasar `v0.26.0`** (`d4aeb2b`) | Quasar vs Basalt (Best) | Quasar vs Upstream SGLang |
|---|---:|---:|---:|---:|---|---|
| **C4 · T1 Cold Prefill** TTFT p50 (`Agg` / `ITL95`) | `2,420.8 ms` (`129.4` / `13.4 ms`) | `716.3 ms` (`454.3` / `9.55 ms`) | `735.4 ms` (`422.7` / `9.35 ms`) | **`622.8 ms`** (**`456.6`** / **`7.84 ms`**) | **`-13.1%` TTFT · `+0.5%` Agg** | **`3.89×` TTFT · `3.53×` Agg** |
| **C4 · T2 Tool Followup** TTFT p50 (`Agg` / `ITL95`) | `130.6 ms` (`626.8` / `13.1 ms`) | `287.5 ms` (`718.9` / `8.85 ms`) | `265.0 ms` (`762.5` / `9.01 ms`) | **`128.1 ms`** (**`934.2`** / **`7.78 ms`**) | **`2.07×` TTFT · `+22.5%` Agg** | **`+49.0%` Agg** |
| **C4 · T3 Patch Edit** TTFT p50 (`Agg` / `ITL95`) | `739.6 ms` (`346.7` / `13.5 ms`) | `139.9 ms` (`922.6` / `9.63 ms`) | `139.5 ms` (`931.7` / `9.66 ms`) | **`111.6 ms`** (**`964.5`** / **`7.72 ms`**) | **`1.25×` TTFT · `+3.5%` Agg** | **`6.63×` TTFT · `2.78×` Agg** |
| **C8 · T1 Cold Prefill** TTFT p50 (`Agg` / `ITL95`) | `4,131.9 ms` (`138.0` / `17.7 ms`) | `861.5 ms` (`661.9` / `12.3 ms`) | `870.2 ms` (`675.8` / `12.2 ms`) | **`710.2 ms`** (**`810.6`** / **`10.2 ms`**) | **`-17.6%` TTFT · `+19.9%` Agg** | **`5.82×` TTFT · `5.87×` Agg** |
| **C8 · T2 Tool Followup** TTFT p50 (`Agg` / `ITL95`) | `196.3 ms` (`922.7` / `16.6 ms`) | `513.9 ms` (`939.6` / `11.7 ms`) | `528.2 ms` (`909.1` / `11.5 ms`) | **`170.0 ms`** (**`1,500.7`** / **`9.25 ms`**) | **`3.02×` TTFT · `+59.7%` Agg** | **`+62.6%` Agg** |
| **C8 · T3 Patch Edit** TTFT p50 (`Agg` / `ITL95`) | `561.2 ms` (`647.4` / `17.6 ms`) | `291.4 ms` (`1,155.4` / `11.8 ms`) | `280.6 ms` (`1,193.1` / `12.2 ms`) | **`145.5 ms`** (**`1,409.7`** / **`9.68 ms`**) | **`1.93×` TTFT · `+18.2%` Agg** | **`3.86×` TTFT · `2.18×` Agg** |

> **Honest `v0.26.0` Takeaway**: Against the latest `2026-12-14/15` builds of **Basalt `main` (`fc94700`)** and **Upstream SGLang `main` (`20261214-42783e2d`)**, **Quasar `v0.26.0`** sweeps **6/6 `C4`+`C8` Multi-Agent turns on BOTH TTFT and throughput** (`C8 T2` hitting **`1,500.7 tok/s`**, `+59.7%` vs Basalt and `3.02×` faster TTFT) and dominates **every `C4–C16` concurrency point at both `T=0.0` (`+16.6%` to `+37.0%`) and `T=0.7` (`+6.2%` to `+36.1%`, `C16 T=0.7 = 2,523.2 tok/s` / `13.13 ms` `ITL95`!)**. **Basalt `fc94700`** retains clear advantages in **cold startup (`1.4 s` API / `13.4–14.5 s` first req)**, **single-stream `C1` (`817.1` `int8` / `763.9` `nvfp4` vs `653.1 tok/s`)**, and **single-stream `128K --kv nvfp4` prefill (`32,425` vs `29,433 tok/s`)**. On `Qwen3.8 Flash-Next` (`1× RTX PRO 6000 · 1.70M KV`), `v0.26.0` (`0074–0077`) also sets new all-time records: **`128K` `15,787.9 tok/s`**, **`184K` `15,619.5 tok/s`**, **16K Agent `C8 T3` `728.4 tok/s`** (first `>700` on 85B!), **`C16 T=0.0` `1,216.4 tok/s` (`ITL95 29.09 ms`)**, **`C16 T=0.7` `1,173.9 tok/s`**, and **`eval-kl 95.83%` Top-1 (`Sym-KL 0.014425`, `6/6 PASS`)**.

> **`v0.30.0` Incremental Gains (Same GPU · `2026-12-18`)**: 4-kernel PDL + Swapped-Grid `ZenMoE-SM120` prefill (`1.04×–1.24×`, saving `9.9–11.6 ms/4K` chunk), full-48L long-`K` SM120 FP16-MMA PDL GEMV (`K<=12800`), hardware `cvt.rn.f16x2.e4m3x2` FP16-MMA `wide_gemm` (`-0.41 to -0.50 ms/step`), Prefill HC v3b, unified QSA MTP KV-only fast path (`DMTP`+`NEXTN`), SM120 `tiny_gemm` MMA (`M<=64`), Triton DFlash2 top-k/top-p (`3×–12.3×`, `6,063×` less HBM), and tool-call EBNF caching shatter long-context and multi-agent records on both flagships: **`Qwen3.8 Flash-Next`** breaks **17K** on `128K` diverse needle (**`17,392.4 tok/s`**, `7.36 s`, **`+521 tok/s`**), hits **`184K 16,840.7 tok/s` (`10.95 s`, `+504 tok/s`)** and **`386K 16,251.3 tok/s` (`23.92 s`, `+496 tok/s`)**, lifts **`C1 T=0.0` decode `+11.3%` to `297.0 tok/s` (`3.37 ms` TPOT)**, **`C4 T=0.0` to `676.0 tok/s` (`5.07 ms` TPOT)**, `16K` Agent `C4 T1` to **`1,302.1 ms`**, and passes direct `v0.29→v0.30` **`eval-kl 96.09%` Top-1 (`Sym-KL 0.01719`, `6/6 PASS`)**; **`Qwen4-35B-A3B`** reaches **`128K 31,498.3 tok/s` (`4.07 s`, `TPOT 1.74 ms` = `575 tok/s`, `+547 tok/s`)**, **`C4 T=0.0 1,206.0 tok/s` (`2.90 ms` TPOT)**, **`C4 T=0.7 1,152.2 tok/s` (`+52.5 tok/s`)**, and all-time lowest `16K` Agent TTFT (**`C4 T1 596.7 ms` / `T3 103.9 ms`**, **`C8 T1 674.9 ms` / `T3 106.6 ms` at `1,527.7 tok/s`, `6.33×` cache**), `5/5` PASS, `0` errors.
>
> **`v0.29.0` Incremental Gains (Same GPU · `2026-12-17`)**: Full-layer SM120 Programmatic Dependent Launch (AOT FP16-MMA HC boundary `1.42×–1.72×`, dual BF16/FP8 PDL GEMV `1,514–1,563 GB/s`, `5.1×–5.8×` PDL MoE router, MoE & QSA verify PDL triggers), Chunk-0 SM120 in-place FP4-pool QSA prefill (`3.39×` vs Triton on `Qwen3.8`, `5.18×` on `Qwen4-35B`), deterministic `TopK-v2` (`2.80×` @ 128K), generalized `d∈{2,3,4,8}` QSA grouped verify MQA, and active-pages CUDA-graph metadata (`3.66×–5.00×`) set new all-time records across both flagships: **`Qwen4-35B-A3B`** reaches **`128K 30,951.4 tok/s` (`4.137 s`, `TPOT 1.73 ms` = `578 tok/s`!)**, first sub-600 ms / sub-690 ms `16K` Agent cold TTFT (**`C4 T1 598.8 ms`**, **`C8 T1 688.6 ms`**), **`C4 T2 1,016.3 tok/s` (`ITL95 7.40 ms`)**, **`C8 T2 1,464.1 tok/s` (`ITL95 9.31 ms`)**, **`C8 T3 1,469.0 tok/s` (`113.0 ms`, `6.09×`)**, and `19,385 MiB` free VRAM; **`Qwen3.8 Flash-Next`** hits **`128K 16,871.1 tok/s` (`7.59 s`, `+368 tok/s`!)**, **`184K 16,337.1 tok/s` (`11.30 s`)**, **`386K 15,754.9 tok/s` (`24.68 s`, `TPOT 2.07 ms` = `483 tok/s`!)**, **`16K` Agent `C8 T1 1,384.0 ms` (`-194 ms / -12.3%`!)**, **`C1 T=0.0 266.9 tok/s` (`TPOT 3.75 ms`)**, and direct `v0.28→v0.29` **`eval-kl 96.61%` Top-1 (`Sym-KL 0.016861`, `6/6 PASS`)**.
>
> **`v0.28.0` Incremental Gains (Same GPU · `2026-12-16`)**: Zero-`normed` HC prefill v2 (`-82 MiB`), hybrid union `FP8-PV` + fused output gate SM120 QSA prefill, 1-launch strided NVFP4 KV store, `G_PAD` DFlash2 conv fusion, GDN padded-chunk skip, and native FP8 E4M3 DFlash2 `2K`-ring draft KV push **`Qwen4-35B-A3B`** past **30K** on `128K` diverse needle (**`30,597.3 tok/s`**, `4.18 s`, `16K` Agent `C8 T1 694.9 ms`, `C16 T=0.0 ITL95 13.41 ms`, `19,295 MiB` free), while pushing **`Qwen3.8 Flash-Next`** to **`128K 16,502.7 tok/s` (`7.76 s`, `1.50 ms` TPOT)**, **`184K 16,260.3 tok/s` (`11.36 s`)**, **`16K` Agent `C8 T2 728.6 tok/s` (`C8 T1 1,578 ms`)**, **`C16 T=0.7 ITL95 28.79 ms`**, **`2,359 MiB` free VRAM (`+660 MiB` vs `v0.27.0`!)**, and **`eval-kl 95.31%` Top-1 (`Sym-KL 0.0174`, PASS)**.
>
> **`v0.27.0` Incremental Gains (Same GPU · `2026-12-15`)**: Adding DFlash2 NVFP4 Marlin draft `lm_head`, 1-launch Triton draft param resolver, zero-temp-alloc PLE prefill, and generalized SM120 FP4-pool QSA sparse prefill (`GRP=12` + Tensor-Core wide kernel) further lifts **`Qwen4-35B-A3B`** to **Deterministic `C1` `687.4 tok/s` (`struct_json 1,034.0`)**, **16K Agent `C4 T3 1,045.2 tok/s` (`2.72 ms` TPOT)**, **`C8 T3 1,551.2 tok/s` (`117.8 ms` TTFT, `6.28×` cache)**, and **`128K` `29,867.2 tok/s` (`4.30 s`)**, while lifting **`Qwen3.8 Flash-Next`** to **`C16 T=0.0 1,241.0 tok/s` (`ITL95 28.93 ms`)**, **`128K 15,877.5 tok/s` (`8.07 s`)**, **`1,699 MiB` free VRAM (`+98 MiB`)**, and **`eval-kl 96.6%–97.7%` Top-1**.

---

## Historical Four-Way Multi-Agent Coding Benchmark (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `2026-12-09`)

**Methodology**: Identical `quasar bench --suite agent --agent-prefix-tokens 16000 --max-tokens 128` (`~19K`-token shared Python/Rust/TS repository prefix, 3 multi-turn SSE rounds: `T1 Cold Prefill → T2 Tool Followup → T3 Patch Edit`, `C4` & `C8`, `T=0.0`) + identical 16-concurrent SSE burst (`C16`, `max_tokens=256`, `T=0.0` & `T=0.7`) on `Qwen4-35B-A3B-NVFP4` (`127.0.0.1:30000`, `1× RTX PRO 6000 · 350 W`).
**Apples-to-Apples Parity**: Both **Quasar `v0.19.11`** and **Upstream SGLang `main`** received an identical 16K JIT warmup followed by `POST /flush_cache` (warm JIT kernels, strictly cold RadixCache — fair parity with Basalt's native AOT C++ binary). All engines ran their latest `2026-12-09` builds:
- **Quasar `v0.19.11`** (`quasar:0.19.11-sm120`): Default `Qwen4-35B` profile (`chunk=2048`, `8.0M` GPU NVFP4 KV, **`19,593 MiB` free VRAM**, `113 s` warm boot), Adaptive DFlash2 (`4,6,8`) + `0.18 GB` Ring + `CLOCK-2` FR-Spec Ring + AOT **`ZenMoE-SM120`** in-place NVFP4 SwiGLU prefill + `0032` Mamba Prompt-End Checkpoint + `0033` Fused QSA Output Gate.
- **Basalt `main` (`cc674b3`, `2026-12-09`, +219 commits, batched DFlash2 CUDA Graphs)**: `--max-context 1048576 --max-running 16 --ple-io ram --vision dynamic`, tested with both `--kv nvfp4` and `--kv int8` (`~1 s` API ready; `~13 s` cold first-load).
- **Upstream SGLang `main` (`lmsysorg/sglang:nightly-dev-cu13-20261209-3517ced1`)**: Official RTX PRO 6000 cookbook (`fp8_e4m3` KV `4.76M` tokens, `3,345 MiB` free VRAM, `NEXTN` 3-step, `mem_fraction_static=0.9`, `chunk=8192`, `--trust-remote-code`, `114 s` warm / `168 s` cold boot).

| Multi-Agent Metric (`Qwen4-35B-A3B-NVFP4`, True SSE) | Upstream SGLang `main` (`3517ced1`, `fp8`+`NEXTN`) | Basalt `main` `cc674b3` (`--kv nvfp4`, `1M`) | Basalt `main` `cc674b3` (`--kv int8`, `1M`) | **Quasar `v0.19.11`** (`8.0M` NVFP4 + `ZenMoE` + `0032/0033`) | Quasar vs Basalt (Best) | Quasar vs Upstream SGLang |
|---|---:|---:|---:|---:|---|---|
| **GPU KV Pool / Ready Free VRAM** | `4.76M` (`fp8`) / `3.3 GB` | `1.05M` (`nvfp4`, lazy) | `1.05M` (`int8`, lazy) | **`8.00M` (`nvfp4`) / `19.6 GB`** | `7.6×` pre-alloc GPU KV | **`1.68×` KV · `5.9×` free VRAM** |
| **C4 · T1 Cold Prefill** TTFT p50/p95 (`Agg` / `TPOT`) | `4,236 / 4,609 ms` (`91.9` / `9.93 ms`) | `735 / 736 ms` (**`423.8`** / **`3.56 ms`**) | `746 / 747 ms` (`417.1` / `3.67 ms`) | **`653.8 / 712.3 ms`** (`413.9` / `4.02 ms`) | **`-11.1%` TTFT** (`-2.3%` Agg) | **`6.48×` TTFT · `4.50×` Agg** |
| **C4 · T2 Tool Followup** TTFT p50/p95 (`Agg` / `TPOT`) | `3,477 / 3,477 ms` (`121.0` / `5.47 ms`) | `289 / 289 ms` (`687.9` / `3.44 ms`) | `294 / 295 ms` (`701.3` / **`3.28 ms`**) | **`125.8 / 126.3 ms`** (**`876.1`** / `3.54 ms`) | **`2.30×` TTFT · `+24.9%` Agg** | **`27.6×` TTFT · `7.24×` Agg** |
| **C4 · T3 Patch Edit** TTFT p50/p95 (`Agg` / `TPOT`) | `3,699 / 3,699 ms` (`115.5` / `4.98 ms`) | `157 / 157 ms` (**`860.5`** / **`3.18 ms`**) | `146 / 146 ms` (`831.9` / `3.53 ms`) | **`113.8 / 114.5 ms`** (`803.1` / `3.92 ms`) | **`1.28×` TTFT** (Basalt `+7.1%` Agg) | **`32.5×` TTFT · `6.95×` Agg** |
| **C4 Prefix-Reuse TTFT Speedup** (p50) | `1.18×` | `3.30×` | `3.39×` | **`5.46×`** (p95 **`5.92×`**) | **`1.61×` stronger** | **`4.63×` stronger** |
| **C8 · T1 Cold Prefill** TTFT p50/p95 (`Agg` / `TPOT`) | `1,582 / 1,587 ms` (`415.6` / `6.76 ms`) | `889 / 890 ms` (`647.5` / `5.18 ms`) | `903 / 905 ms` (`651.2` / `4.88 ms`) | **`725.1 / 726.0 ms`** (**`774.1`** / **`4.65 ms`**) | **`-18.4%` TTFT · `+18.9%` Agg** | **`2.18×` TTFT · `+86.3%` Agg** |
| **C8 · T2 Tool Followup** TTFT p50/p95 (`Agg` / `TPOT`) | `246 / 246 ms` (`914.4` / `6.49 ms`) | `507 / 508 ms` (`911.2` / **`4.42 ms`**) | `554 / 555 ms` (`882.1` / `4.61 ms`) | **`135.7 / 205.5 ms`** (**`1,252.3`** / `4.74 ms`) | **`3.74×` TTFT · `+37.4%` Agg** | **`1.81×` TTFT · `+37.0%` Agg** |
| **C8 · T3 Patch Edit** TTFT p50/p95 (`Agg` / `TPOT`) | `285 / 285 ms` (`894.6` / `6.11 ms`) | `293 / 293 ms` (`1,126.0` / **`4.30 ms`**) | `284 / 284 ms` (`1,142.5` / `4.52 ms`) | **`119.7 / 120.8 ms`** (**`1,354.0`** / `4.64 ms`) | **`2.37×` TTFT · `+18.5%` Agg** | **`2.38×` TTFT · `+51.4%` Agg** |
| **C8 Prefix-Reuse TTFT Speedup** (p50) | **`5.96×`** *(high T1 base)* | `2.22×` | `2.15×` | `5.68×` (p95 `4.45×`) | **`2.56×` stronger** | `T2/T3` abs TTFT **`1.8×–2.4×`** faster |
| **C16 `T=0.0` Burst** (`Agg` / `TTFT` / `TPOT` / `ITL95`) | `1,725.8` (`428 ms` / `7.16 ms` / `17.9 ms`) | `2,222.6` (`317 ms` / `4.98 ms` / `17.6 ms`) | `2,319.9` (`310 ms` / `4.99 ms` / **`16.9 ms`**) | **`2,888.3 tok/s`** (**`110.5 ms`** / **`4.66 ms`** / `21.9 ms`) | **`+24.5%` Agg · `2.80×` TTFT** | **`+67.4%` Agg · `3.87×` TTFT** |
| **C16 `T=0.7` Burst** (`Agg` / `TTFT` / `TPOT` / `ITL95`) | `452.3` (`6,924 ms` / `7.86 ms` / `20.2 ms`) | `2,285.0` (`195 ms` / `5.54 ms` / **`16.6 ms`**) | **`2,288.3`** (**`190 ms`** / **`5.34 ms`** / `17.9 ms`) | `1,766.4` (`552 ms` / `6.16 ms` / `19.9 ms`) | Basalt `+29.5%` *(see note)* | **`3.91×` Agg · `12.6×` TTFT** |

> **Honest Multi-Agent Takeaway**: Against the latest `2026-12-09` builds of both **Basalt `main` (`cc674b3`, now featuring Batched DFlash2 CUDA Graphs)** and **Upstream SGLang `main` (`3517ced1`)**, **Quasar `v0.19.11`** sweeps **6/6 `C8` metrics**, wins **every `C4` TTFT**, and sets a **new all-time single-GPU `C16 T=0.0` record of `2,888.3 tok/s`** (`+24.5%–+30.0%` over Basalt, `+67.4%` over Upstream SGLang, `2.8×–3.9×` lower TTFT). On `C8` multi-turn tool-calling (`T2`), Quasar's RadixCache + Mamba Prompt-End Checkpoint (`0032`) + AOT `ZenMoE-SM120` delivers **`3.74×–4.08×` lower TTFT** (`136 vs 507–554 ms`) and **`+37%–+42%` higher throughput** than Basalt. **Basalt `cc674b3`** retains real wins in **cold API startup (`~1 s` lazy / `~13 s` cold)**, **tight `C4` decode tail (`TPOT 3.18–3.56 ms`, `C4 T3` `860.5` vs `803.1 tok/s`)**, and **back-to-back `C16 T=0.7` burst (`2,288` vs `1,766 tok/s`)** where Quasar `v0.19.11` saw a `552 ms` first-`T>0` cold-compile TTFT stall.
>
> **`v0.20.0` Leap (`0040–0043` + AOT SM120 PTX NVFP4 Tensor-Core QSA Verify + Fused Output Gate + `DFlashAuxOverlap` + Tail-Window Prefill Tap)**: On the exact same `Qwen4-35B` multi-agent benchmark, **`v0.20.0`** breaks records across every turn: **`C4 T1 637.3 ms / 431.2 tok/s`** (beats Basalt `cc674b3` on BOTH TTFT and Agg!), **`C4 T2 950.8 tok/s` (`3.20 ms` TPOT, `+35.6%` vs Basalt!)**, **`C8 T1 716.7 ms` (`ITL95 12.58 ms`, cut nearly `2×`!)**, **`C8 T2 1,348.4 tok/s` (`4.06 ms` TPOT — beats Basalt `4.42 ms` & `+48.0%` Agg!)**; standalone `full` hits **`C4 T=0.0 1,080.0 tok/s`**, **`C8 T=0.0 1,550.0 tok/s`**, all-time lowest **`C16 T=0.0 ITL95 = 13.78 ms`** & **`C16 T=0.7 ITL95 = 14.53 ms`**, **`128K 29,532 tok/s` (`1.89 ms` TPOT)**, and **`441K HIT` (`1.66 ms` TPOT = `602 tok/s`)**!
>
> **`v0.21.0` Leap (`0044–0049` + Zero-Dead-Zone SM120 HC MIX2 `M=1..255` + GDN `in_proj_ba` BF16 GEMV + Adaptive-Width Early Aux Commit + Agent Session-Affinity Pinning)**: Closing the `M=65..255` HyperConnection dead zone (`98.3 → 22.5 us` = `4.36×` on Qwen3.8, `81.9 → 20.5 us` = `4.00×` on Qwen4-35B Cold-L2, `cos=0.999994`) + `0044`/`0047` zero-copy early aux commit across widths `4,6,8` + `0048` session-affinity Radix/Mamba pinning + `0049` `in_proj_ba` BF16 split-K GEMV (`2.50×`, bit-exact) lifts **`Qwen4-35B` `C16 T=0.0` `+23.7%` (`1,862.0 → 2,303.4 tok/s`)**, **`C16 T=0.7` `+19.6%` (`1,817.9 → 2,174.0 tok/s`, `TPOT 6.07 ms`, `ITL95 15.05 ms`)**, warm boot to **`85 s`**, `C8 T2` peak **`1,369.5 tok/s` (`+50.3%` vs Basalt `cc674b3`!)**, and `C8 T3` **`1,347.8 tok/s` (`119.2 ms` TTFT, `5.97×` cache)**; and pushes **`Qwen3.8 Flash-Next`** to new all-time records **`128K HIT 15,691.5 tok/s` (`8.164 s`)**, **`C16 T=0.7 = 1,119.4 tok/s` (`ITL95 30.38 ms`)**, **`C16 T=0.0 1,161.0–1,179.5 tok/s`**, **`eval-kl 97.14%` Top-1 (`Mean Sym-KL = 0.01359`)**, and **`99.2%` (`6,464/6,515`)** Turn-2 cache hit under 12 noisy unpinned requests!
>
> **`v0.22.0` Leap (`0050–0054` — GDN ReplaySSM Lazy-Fold `MCL=32` + Hybrid SM120 `fp8tc` + Dual-Path `qf_moe_tc`/DP4A Fused Shared-Expert Gate-Add + Online `T_step` Calibration + `--adaptive-verify-bs-caps` + `--reasoning-effort-kv-budget`)**: Eliminating `1.81 GB` per-step SSM flushes (`5×` fewer flushes, `-0.89 ms/step` Cold-L2, `cos=0.999996` vs FP32) + dual-path shared-expert epilogue fusion (`1.19×–1.95×` Cold-L2 DP4A, `-15.4–-26.6 us/L`) + hybrid SM120 `fp8tc` (`1.13×–2.16×` Cold-L2) + exact W8A16 Q4 `lm_head` (`1.15×–1.20×`) + online `T_step` EMA calibration pushes **`Qwen4-35B`** to **`C1 Decode 600.4 tok/s` (`+15.0%`, `TPOT 1.67 ms`, first `>600` C1!)**, **`C8 T=0.0 1,504.0`** (`+6.2%`), **`C8 T=0.7 1,386.6`** (`+6.6%`), **`C16 T=0.7 2,209.1 tok/s` (`ITL95 15.87 ms`)**, Agent **`C8 T3 1,349.3 tok/s` (`6.12×` cache)**; and lifts **`Qwen3.8 Flash-Next`** to **`eval-kl 97.14%` Top-1 (`6/6 PASS`)**, **`C1 Decode 260.6 tok/s` (`+14.5%`, `TPOT 3.84 ms`)**, **`C4 T=0.7 509.2`** (`+5.1%`), **`C8 T=0.0 790.2`**, **`C16 T=0.0 1,160.1 tok/s` (`ITL95 29.81 ms` sub-30 ms!)**, **`C16 T=0.7 1,156.5 tok/s`**, and Agent **`C4 T3 521.2` / `C8 T3 671.2 tok/s`**!
>
> **`v0.23.0` Leap (`0055–0059` — Staggered Cycle-0 GDN ReplaySSM Flush + Full-Layer DFlash2 FP8 `qkv_proj`/`flat_kv` + Single-Pass GDN Tuple Commit + SM120 GDN V-Tile Tuning + Long-Context QSA JIT Prewarm + Q38 DP4A `T<=6` + `--mixed-effort`)**: Cutting `C16` flush bursts `4×` (`16→4/16`), converting the final 5 DFlash2 BF16 `qkv_proj` + stacked `flat_kv` layers to online rowwise-FP8 (`1.45×–2.33×` Cold-L2, `+65–105 MB` VRAM), backporting SGLang `#57301` single-pass lossless tuple commit (`1.20×`, `torch.equal`), tuning SM120 GDN circular verify V-tiles (`1.29×–1.40×` Cold-L2, `cos=1.000000`), and prewarming SM120 `qsa_fp4_prefill_sm120` + `fast_topk(512)` at startup pushes **`Qwen3.8 Flash-Next`** past **`1,200 tok/s` for the first time (`C16 T=0.0 = 1,200.6 tok/s`, `ITL95 29.43 ms`)**, **`C1 Decode 272.7 tok/s` (`TPOT 3.67 ms`)**, **`C4 T=0.0 568.3` (`TPOT 5.97 ms`)**, **`C8 T=0.0 794.5` (`ITL95 25.96 ms`)**, **`128K HIT 15,771.5 tok/s` (`8.122 s`)**, **`eval-kl 96.61%` Top-1 (`6/6 PASS`)**, and **`--mixed-effort` 6/6 PASS (`C8` `3.22×` p50 / `4.43×` p95 cache)**; and drives **`Qwen4-35B-A3B`** to **`C16 T=0.0 2,428.4 tok/s` (`ITL95 13.54–13.67 ms`, `-50%` tail!)**, **`C16 T=0.7 2,311.4 tok/s` (`ITL95 13.91–14.07 ms`)**, **`C4 T=0.0 1,048.5` (`ITL95 8.69 ms`)**, **`C8 T=0.7 1,459.3` (`ITL95 11.92 ms`)**, and **first-request `128K HIT 29,545.0 tok/s` (`4.336 s`, `2.53×` faster cold 128K!)**!
>
> **`v0.24.0` Leap (`0060–0065` — DFlash2 Direct-Write Context KV + QSA Straddled Mixed-Chunk Unlock + Mamba Branch-Tail Checkpoints + Async Batched HiCache + Adaptive Survival Pruning `0.25` + Host `mlock` + Wave 3 Single-Pass FP8TC & Prefill `M>128` FP8TC)**: Combining direct-write DFlash2 context KV (`0060`, `#57462`, `torch.equal`), QSA straddled extend compression (`0061`, `#56050`) unlocking `--enable-mixed-chunk` (`-17% to -39%` mixed-load decode ITL!), Mamba branch+tail checkpoints (`0062`, `#54989`, `99.0%` post-fork Turn-2 reuse), async batched HiCache (`0063`, `#40363`), bit-exact cumulative-survival verify pruning (`0064`, auto `0.25`), graceful host `mlock` (`0065`), and Wave 3 SM120 single-pass register-resident FP8TC quant + zero-copy `_scaled_mm(out=out)` + prefill `M>128` native FP8TC (`2.13×–3.29×`) sets new all-time records across both flagships: **`Qwen3.8 Flash-Next`** hits **`C4 T=0.0 636.7 tok/s` (`+12.0%`, `TPOT 5.32 ms`)**, **`C8 T=0.0 937.8 tok/s` (`+18.0%`, `ITL95 20.45 ms`)**, **`C8 T=0.7 895.3 tok/s` (`ITL95 20.25 ms`)**, **`C16 T=0.0 1,200.8–1,249.9 tok/s`**, **`C16 T=0.7 1,147.5–1,185.5 tok/s` (`ITL95 28.79 ms`!)**, 16K Agent **`C8 T3 683.9 tok/s`**, **`128K HIT` (`15,479–15,759 tok/s`)**, **`5/5` PASS**, and **`eval-kl 96.35%` Top-1 (`Mean Sym-KL 0.01586`, `6/6 PASS`)**; **`Qwen4-35B-A3B`** hits **`C1 T=0.0 525.8 tok/s` Agg (`572.6` decode, `TPOT 1.75 ms`)**, **`C4 T=0.0 1,138.9`**, **`C8 T=0.0 1,684.2`**, **`C16 T=0.0 2,474.1 tok/s`**, **`C16 T=0.7 2,400.2 tok/s` (`ITL95 13.73 ms`!)**, 16K Agent **`C8 T3 1,441.5 tok/s` (`113.5 ms` TTFT, `6.29×` cache!)**, and **`128K HIT 29,330.6 tok/s` (`4.374 s`, `TPOT 2.14 ms`)**!
>
> **`v0.25.0` Leap (`0066–0073` — Qwen4/Qwen3.8 PLE Triton Fusion Trilogy + SM120 QSA 4-Row Grouped Verify MQA + Early Draft Embed Share + HiCache Mamba Slot Parking + EAGLE Post-Verify Graph Bounds + SM120 MTP NVFP4 Marlin Draft `lm_head` + Qwen4 Tool-Media Order)**: Fusing 48L/40L PLE `norm-gate-norm` (`6.10×–8.26×` Cold-L2, `cos=1.000000`) & decode/varlen/verify `short-conv` (`1.35×–2.67×`, bit-exact), unlocking SM120/SM121 4-row grouped `[16, 128]` MMA verify MQA across BOTH NEXTN `W=4` & DFlash2 `B=4/8/12/16` (`2.33×–5.15×` at 128K, `max_err=0.00000`), reclaiming `+1.60 GB` VRAM before KV sizing (`0069`), and quantizing SM120 MTP draft `lm_head` to NVFP4 Marlin (`3.56×` smaller, `3.08×–3.38×` vs BF16 / `1.57×–1.64×` vs FP8) lifts **`Qwen3.8 Flash-Next`** to **`eval-kl 97.66%` Top-1 (`375/384`, all-time highest!)**, **`+322 MiB` extra free VRAM (`1,537 MiB`)**, **`C1 +15.2%` (`TPOT 3.93 ms`)**, **`C2 418.4 tok/s` (`+27.2%` all-time record!)**, **`C16 T=0.0 1,201.7` (`TPOT 10.79 ms`, `ITL95 29.12 ms`)**, 16K Agent **`C4 T2/T3 447.9/482.6`**, **`C8 T2/T3 653.8/670.3`**; and drives **`Qwen4-35B-A3B`** 16K Multi-Agent to all-time records **`C4 T1 477.8`**, **`C4 T2 986.3` (`TPOT 2.93 ms` — first sub-3 ms `C4`!)**, **`C8 T1 804.5`**, **`C8 T2 1,407.9` (`TPOT 3.95 ms` — first sub-4 ms `C8`!)**, **`C8 T3 1,496.9 tok/s`**, `C8 ITL95 9.99 ms`, `C16 T=0.0 ITL95 14.49 ms`, and **`128K HIT 29,337.0 tok/s`**!

---

## Verified Four-Way Optimal-Config Head-to-Head (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `2026-12-08`)

**Methodology**: True SSE streaming (`quasar bench --suite full --max-tokens 256 --needle-tokens 435000`, `stream: true`, `stream_options: {include_usage: true}`) plus a deterministic 3-prompt C1 suite (`prose`, `coding`, `struct_json`, `T=0`, `max_tokens=256`) on `127.0.0.1:30000`. Every engine ran its **latest `2026-12-08` build** with its **optimal 96 GB RTX PRO 6000 configuration** (`max_running=16`, native `1M` context where supported) on the exact same 350 W GPU:
- **Quasar `v0.19.8`**: `8.0M` GPU NVFP4 KV (`20.18 GB` free; optional `12M` via `--profile qwen4-35b-12m`), GPU-resident FP8 PLE, Adaptive DFlash2 (`4,6,8`) + `0.18 GB` Ring + `0030`/`0031` DFlash2 online rowwise-FP8 (25 backbone layers + `fc`) + **Dynamic Context-Union FR-Spec GPU Ring (`96K + 1,024 = 99,328` static CUDA-graph rows)** + **Fused `G1+SwiGLU+Quant2` SM120 FP4 TC MoE (`qf_moe_tc`, `T>=9`)** + B12x + `0029` 1M FP4 QSA.
- **Basalt `main` (`b22da87`, +299 commits after `v0.7.1`, compiled SM120a)**: `--max-context 1048576 --max-running 16 --ple-io ram --vision dynamic` (DFlash2 `spec=8`), tested with BOTH `--kv int8` (`elastic_kv_ceiling=7.89M`) and `--kv nvfp4` (`elastic_kv_ceiling=13.22M`).
- **Upstream SGLang `main` (`nightly-dev-cu13-20261208-51d9f3de`)**: Official RTX PRO 6000 cookbook (`fp8_e4m3` KV, `NEXTN` 3-step, GPU PLE, `flashinfer` linear-attn). *(Note: on SM120, upstream `main` currently crashes on `--qsa-indexer-dtype fp8_e4m3`, `--kv-cache-dtype nvfp4`, `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`, and `DFLASH` `bs=8`/`bs=4`.)*

| Metric (True SSE Streaming, `max_tokens=256`) | Upstream SGLang `main` (`51d9f3de`, `fp8`+`NEXTN`) | Basalt `main` `b22da87` (`--kv int8`, `1M`, `ple-io=ram`) | Basalt `main` `b22da87` (`--kv nvfp4`, `1M`, `ple-io=ram`) | **Quasar `v0.19.8`** (`8.0M` NVFP4 KV + Dyn FR-Spec + Fused TC MoE) | Quasar vs Basalt `main` (`int8` / `nvfp4`) |
|---|---:|---:|---:|---:|---|
| **Functional/VL/Anthropic Gates** | `4/5` (**FAIL** Anthropic) | **`5/5` PASS** | **`5/5` PASS** | **`5/5` PASS** | Tie (both beat SGLang `main`) |
| **Warm Startup / GPU KV Pool** | `140 s` / `2.34M` (`fp8`) | **`15 s`** / `7.89M` (RAM PLE) | **`13 s`** / **`13.22M`** (RAM PLE) | `24.2 s` engine (`36 s` warm container) / `8.00M` (GPU PLE, `20.2 GB` free; `12M` profile available) | Basalt `2.4–2.8×` boot & elastic KV via RAM PLE; Quasar `3.9×` boot & `3.4×` KV vs SGLang |
| **Deterministic C1 3-Prompt Avg** (`prose`/`code`/`json`) | `262.4` (`220`/`252`/`315`) | **`821.4`** (`474`/`918`/`1,072`) | `693.5` (`504`/`643`/`934`) | **`661.2–693.3`** (`358–402` / **`601–695`** / **`983–1,025`**!) | **Tied w/ Basalt `nvfp4`** (`struct_json` **`1,025 tok/s`**, `+10%` vs Basalt `nvfp4`!); Basalt `int8` `+18%` avg; Quasar **`2.6×`** SGLang |
| **Bench C1 `T=0.0` Decode / ITL95** | `234.4` (`9.45 ms`) | `526.9` (**`4.79 ms`**) | `506.3` (**`4.76 ms`**) | **`581.4–621.5 tok/s`** (`5.87 ms`) | Basalt `-1.1 ms` step; Quasar **`2.5×–2.7×`** SGLang |
| **C2 `T=0.0` Agg / TTFT p50** | `305.5` (`547.1 ms`) | `651.1` (`66.7 ms`) | `649.7` (`67.4 ms`) | **`710.9–720.7 tok/s`** (`71.3 ms`) | **Quasar `+9.2%–+10.9%`** |
| **C4 `T=0.0` Agg / TTFT p50** | `582.4` (`328.1 ms`) | `957.9` (`146.2 ms`) | `931.7` (`159.4 ms`) | **`982.6–1,003.6 tok/s` (`68.2 ms`)** | **Quasar `+2.6%–+7.7%`** (`2.1×–2.3×` lower TTFT) |
| **C8 `T=0.0` Agg / TTFT p50** | `1,104.6` (`61.2 ms`) | `1,303.2` (`281.4 ms`) | `1,322.4` (`286.6 ms`) | **`1,507.4 tok/s` (`60.2 ms`)** | **Quasar `+14.0%–+15.7%`** (`4.7×` lower TTFT) |
| **C16 `T=0.0` Agg / TTFT / TPOT** | `1,421.7` (`492.6 ms` / `8.87 ms`) | `1,737.2` (`556.8 ms` / `6.39 ms`) | `1,718.9` (`554.6 ms` / `6.66 ms`) | **`2,443.2 tok/s` (`118.5 ms` / `5.58 ms`)** | **Quasar `+40.6%–+42.1%`** (`4.7×` lower TTFT, `15.0 ms` ITL95!) |
| **C4 `T=0.7` Agg / TTFT p50** | `659.2` (`37.0 ms`) | `888.5` (`145.6 ms`) | `895.7` (`152.6 ms`) | **`930.7 tok/s` (`57.2 ms`)** | **Quasar `+3.9%–+4.7%`** (`2.5×–2.7×` lower TTFT) |
| **C8 `T=0.7` Agg / TTFT p50** | `1,073.6` (`61.4 ms`) | `1,275.6` (`299.5 ms`) | `1,241.4` (`277.7 ms`) | **`1,436.5–1,525.9 tok/s` (`114.8 ms`)** | **Quasar `+12.6%–+22.9%`** (`2.4×–2.6×` lower TTFT) |
| **C16 `T=0.7` Agg / TTFT / TPOT** | `1,433.3` (`593.5 ms` / `8.45 ms`) | `1,706.3` (`557.6 ms` / `6.63 ms`) | `1,678.1` (`563.6 ms` / `6.82 ms`) | **`2,264.6 tok/s` (`121.1 ms` / `6.00 ms`)** | **Quasar `+32.7%–+35.0%`** (`4.6×` lower TTFT, `16.0 ms` ITL95!) |
| **128K Diverse Needle (True TTFT)** | `7,886 tok/s` (`16.24 s`, HIT) | `29,549 tok/s` (`4.33 s`, HIT) | **`31,697 tok/s` (`4.04 s`, HIT)** | `28,944 tok/s` (`4.42 s`, HIT; `29,548` w/ FP8-PV) | Basalt `nvfp4` `+9.5%` (tied w/ `int8`) |
| **438K Diverse Needle (True TTFT)** | `17,624 tok/s` (`24.84 s`, HIT) | `24,526 tok/s` (`17.85 s`, HIT) | **`26,351 tok/s` (`16.61 s`, HIT)** | `25,153 tok/s` (`17.41 s`, HIT, **`1.69 ms` TPOT**!) | Basalt `nvfp4` `+4.8%`; Quasar **`+2.6%–+4.8%`** vs `int8` |

> **Honest Takeaway**: Even against today's **`Basalt main` (`b22da87`, +299 commits)** at its optimal 96 GB 1M-ctx config (`--max-running 16 --ple-io ram`), the strengths are crystal clear: **Basalt** wins **single-user C1 `--kv int8` (`821` vs `661–693 tok/s` avg)**, **cold startup (`13–15 s` vs `24.2 s` engine / `36 s` warm container)**, **elastic KV ceiling via RAM-offloaded PLE (`13.2M` `nvfp4`)**, and **`--kv nvfp4` 128K/438K prefill (`+4.8%–+9.5%`)**. **Quasar `v0.19.8`** ties Basalt `--kv nvfp4` at C1 (`struct_json` **`1,025.0 tok/s`**, `0.98 ms` TPOT!), decisively dominates **Upstream SGLang `main` (`2.6×` C1, `+58%–+72%` C16, `3.4×` KV, `3.9×` boot, zero SM120 crashes)**, and widens its lead over **Basalt `main`** at **multi-agent concurrency (`C2–C16`: `+9%–+42%` higher throughput, `2.1×–4.7×` lower TTFT, and lower per-request TPOT at C16)**, **native HF safetensors** (zero `.basalt` conversion), **multi-GPU `TP > 1` (`qf_moe_tc`)**, and **coexisting `0.18 GB` Draft KV Ring + L2 DRAM / L3 NVMe `fast_file` persistence**.

---

## `v0.19.5` – `v0.19.8` Engine Microbenchmarks & Live Verification (`1× RTX PRO 6000 Blackwell · 350 W`)

### 0. Fused `G1 + SwiGLU + QuantAct2` SM120 FP4 TC MoE (`v0.19.8`, 200 MB Cold-L2, Bit-Exact)

Single 4-warp `kTileI=64` kernel (`nvfp4_gemm1_swiglu_quant_tc_4w_kernel` in `qf_moe_tc.cu`) eliminating `w13_out` BF16 global round-trip, `swiglu_quant_act2_tc_kernel` launch, and 2× `A_acts` reads (`max_diff = 0.000000`, 100.00% bit-exact across 6 shapes):

| `T` (`Qwen4-35B`, `H=2048, I=512, K=8, E=256`, Cold L2) | `v0.19.7` Unfused TC | **`v0.19.8` Fused TC** | Speedup | Saved across 40L |
|---|---:|---:|---:|---:|
| `T=8` (`bs=1, K=8`) | `87.0 µs` | **`78.8 µs`** | **`1.10×`** | `-0.328 ms` (`DP4A 77.8 µs` stays active `T<=8`) |
| `T=12` | `105.5 µs` | **`98.3 µs`** | **`1.07×`** | **`-0.287 ms`** (beats `DP4A` by `-0.246 ms`!) |
| `T=16` | `117.8 µs` | **`110.6 µs`** | **`1.06×`** | `-0.287 ms` |
| `T=32` | `159.7 µs` | **`147.5 µs`** | **`1.08×`** | `-0.490 ms` |
| `T=64` | `179.2 µs` | **`163.8 µs`** | **`1.09×`** | **`-0.614 ms`** |

### 1. Generalized SM120 FP4 TC MoE (`qf_moe_tc`, `v0.19.5`) vs FlashInfer CUTLASS (`T=16`, Bit-Exact)

| Shape `(H, I_shard, top_k, E, TP)` | `qf_moe_tc` | FlashInfer CUTLASS | Speedup | Accuracy (`cos` / `relL2` / bit-exact) |
|---|---:|---:|---:|---|
| `(2048, 512, 8, E=256, TP=1)` (Qwen4-35B) | **`25.4 µs`** | `86.1 µs` | **`3.39×`** | `1.000000` / `0.00000` / **100.0%** |
| `(2048, 256, 8, E=256, TP=2)` | **`18.9 µs`** | `68.0 µs` | **`3.60×`** | `1.000000` / `0.00000` / **100.0%** |
| `(2048, 128, 8, E=256, TP=4)` | **`16.4 µs`** | `59.0 µs` | **`3.59×`** | `1.000000` / `0.00000` / **100.0%** |
| `(2048, 64, 8, E=256, TP=8)` | **`16.3 µs`** | `57.4 µs` | **`3.51×`** | `1.000000` / `0.00000` / **100.0%** |
| `(2560, 640, 10, E=512, TP=1)` (Qwen3.8) | **`119.6 µs`** | `181.1 µs` | **`1.51×`** | `1.000000` / `0.00000` / **100.0%** |
| `(2560, 320, 10, E=512, TP=2)` (`k%128=64` tail) | **`26.2 µs`** | `103.9 µs` | **`3.97×`** | `1.000000` / `0.00000` / **100.0%** |
| `(4096, 1024, 8, E=128, TP=1)` (Generic large) | **`222.4 µs`** | `290.4 µs` | **`1.31×`** | `1.000000` / `0.00000` / **100.0%** |
| `(1024, 192, 16, E=1024, TP=2)` (`E=1024+K=16+k64`) | **`16.9 µs`** | `75.6 µs` | **`4.47×`** | `1.000000` / `0.00000` / **100.0%** |

### 2. `v0.19.6` Coexisting Ring+NVMe HiCache, 1M FP4 QSA Prefill & Warm Startup (`Qwen4-35B`, `8.0M` KV)

- **DFlash2 `0.18 GB` Ring + L3 NVMe `fast_file` Cold-Restart Verification**: `8.0M` GPU NVFP4 KV (`20.20 GB` free) + `17.96 GB` L2 DRAM + L3 NVMe; Turn-2 `128K` L1/L2 hit in **`0.213 s`** (`99.96%` cached, `452.4 tok/s`), followed by full container cold restart restoring flushed prefix pages from NVMe and answering the exact needle at **`464.3 tok/s`** DFlash2 decode (`0` errors).
- **1M SM120 FP4 Tile-Union QSA Prefill (`0029`, `MAX_CONTEXT_TOKENS=1048576`)**: Diverse non-repetitive **438,038-token** needle (`cached=0`, `depth=50%`) **HIT** at **`25,344.4 tok/s`** (`TTFT=17.283 s`, `TPOT=3.42 ms` @ 438K, `0` errors).
- **Persistent Cache Warm Startup (`XDG_CACHE_HOME` → `SGLANG/TRITON/TILELANG/FLASHINFER` + 7 Decode Buckets)**: Engine startup dropped from `~124 s` wall (`~105 s` engine) → **`24.19 s` engine** (`load_weight=10.10 s`, **`cuda_graph=3.01 s`** vs `18.51 s` = **`6.1×` faster!**) / **`44 s` full `docker restart` + `/health`** (`~34 s` clean container start), `19.58 GB` free VRAM.

---

## Verified Reference Results (`1× NVIDIA RTX PRO 6000 Blackwell 96 GB · 350 W`)

### `Qwen4-35B-A3B-NVFP4` (Native 1M Context, GPU-Resident FP8 PLE + 96K FR-Spec)

| Hardware | Quasar | Speculative Mode | KV Pool (NVFP4) | C1 (`T=0`) | C4 (`T=0`) | C16 (`T=0`) | C16 (`T=0.7`) | Longest Needle HIT | VL 5/5 |
|---|---|---|---|---:|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.2` | **Adaptive DFlash2 (`4,6,8`) + CUDA Fusion (`0028`) + Ring (`0.18 GB`) + B12x + SM120 FP4 Tile-Union QSA (`0029`)** | **8.0M GPU** (`19.4 GiB` free!) | **649.3** code / **1,028.3** math (**>1K C1!**) | `729.3` (`T=0.7`) | **2,554.3–2,626.2 tok/s** | `1,614.9 tok/s` | **36K `31,071`** (`31,456` FP8-PV, **`+36%`**) · **146K `27,809`** (`28,201` FP8-PV, `+8.5%`) · **246K `27,980`** (`28,358` FP8-PV) · **435K HIT** | **PASS** (`R=red B=blue`, `0.103 s`) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.1` | **Adaptive DFlash2 (`4,6,8`) + Draft KV Ring (`trtllm_mha`, `0.18 GB`) + B12x (`256`)** | **8.0M GPU** (`19.6 GiB` free!) | **599.8** code / **940.0** math | `765.8` (`T=0.7`) | **2,621.9 tok/s** | `1,450.4 tok/s` | **435K HIT** (**`27,349 tok/s`**, `15.89 s`) · **146K** **`29,015 tok/s`** | **PASS** (`R=red B=blue`, `0.106 s`) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.1` | **Adaptive DFlash2 + B12x + L2/L3 NVMe `fast_file` (`0026`)** | **4.0M GPU + 20 GB RAM + NVMe** | — | — | — | — | **146K L2 DRAM `0.431 s` (`339K tok/s`)** · **Pure L3 NVMe cold restart `0.898 s` (`162.6K tok/s`, 99.97% hit)** | **PASS** (`0` errors) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.0` | **Adaptive DFlash2 (`4,6,8`) + B12x MoE (`256`)** | **4.0M GPU** (`21.4 GiB` free) | **640.7** code / **725.5** math | 975.9 (`1,139.3` `T=0.7`) | 2,374.9 tok/s | **2,338.8 tok/s** (`+27.6%`) | **386K HIT** (**`29,114 tok/s`**, `13.26 s`, **`+30.1%`**) · **579K HIT** (`24,847 tok/s` @ `chunk=4096`) | **5/5 PASS** (`R=red B=blue`, `0.200 s`) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.17.0` | **Adaptive DFlash2** (`K ∈ {4,6,8}`) | **4.0M GPU** (`21.8 GiB` free) | **637.8** code / **751.2** math (`373.0` short) | 976.8 (`1,025.3` `T=0.7`) | **2,546.5 tok/s** (`+14.9%`) | 1,833.1 tok/s | **128K HIT** (`24,405 tok/s`, `5.25 s`) | **5/5 PASS** (`R=red B=blue`) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.17.0` | **DMTP** (`Piggy12/Qwen4-35B-A3B-dmtp`) | **3.26M GPU** (`5.1 GiB` free) | **556.3** code / **583.9** math (`404.3` short) | 781.0 (`883.0` `T=0.7`) | 1,676.8 tok/s | **1,955.8 tok/s** | **128K HIT** (`18,790 tok/s`, `6.82 s`) | **5/5 PASS** (`R=red B=blue`) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.12.0+` | **DFlash2** (`bs=8`, static) | 4.0M | **532.8 tok/s** | **1,297.8 tok/s** | 2,215.4 tok/s | 2,226.0 tok/s | **580K HIT** (`21,882 tok/s`) | **5/5 PASS** |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.13.0+` | **NEXTN** (3-step) + 32 GB HiCache | **4.0M GPU + 4.30M RAM** | 439.3 tok/s | 1,245.5 tok/s | **2,646.2 tok/s** | **2,498.9 tok/s** | **1.01M HIT** (`18,405 tok/s`) | PASS |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.10.0+` | **NEXTN** (`--profile qwen4-35b-8m`) | **8.0M GPU** | 421.0 tok/s | 1,229.0 tok/s | 2,492.2 tok/s | 2,194.3 tok/s | **845K HIT** (`19,944 tok/s`) | PASS |

### `Qwen3.8 Flash-Next 524K NVFP4` (`qwen38-flash-next`, YaRN ×2, Host PLE + Embed Offload)

| Hardware | Quasar | Speculative Mode | KV Pool (NVFP4) | C1 (`T=0`) | C4 (`T=0`) | C16 (`T=0`) | C16 (`T=0.7`) | Longest Needle HIT | VL 5/5 |
|---|---|---|---|---:|---:|---:|---:|---|---|
| 1× RTX PRO 6000 (96 GB, 350 W) | **`v0.20.0`** | **AOT SM120 PTX NVFP4 TC QSA Verify + Fused Gate (`0043`) + `DFlashAuxOverlap` + `owned=True` + Tail-Window Prefill Tap (`0041`) + Zero-Dead-Zone MoE + `chunk=4096` + Adaptive DFlash2 Ring (`mamba=64`)** | **1,700,000** (`3.25× 524K`, `1.83 GiB` free) | `234.4` decode (`128K` **`2.73 ms` TPOT!**) | **`522.0`** (`ITL95 18.54 ms`) · Agent `C4 T3` **`470.8 tok/s`** (`4.23 ms`, **`+24%`**!) | **`1,142.2 tok/s`** (**`ITL95 30.54 ms`!**) | **`1,104.1 tok/s`** (**`ITL95 30.42 ms`!**, `eval-kl` **`95.83%` / `KL=0.0172`**) | **128K `15,470 tok/s`** (`8.28 s`, **`2.73 ms` TPOT!**) · **184K `15,306`** (`12.07 s`) · **474K HIT `13,647`** (**`2.85 ms` TPOT**) | **5/5 PASS** (`0` errors) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.12` | **Zero-Dead-Zone SM120 MoE (`DP4A T<=2` + `TC<=128` + `Zen>=129`) + `0034–0039` (Fused 24→2 Verify Commit, VLM Graph, Det. `fast_topk`, Sampling Prewarm) + `chunk=4096` + Adaptive DFlash2 Ring (`mamba=64`)** | **1,700,000** (`3.25× 524K`, `1.67 GiB` free) | **`279.9` decode** (`3.57 ms` TPOT) | **`532.0`** · Agent `C8 T3` **`633.2 tok/s`**! | **`1,143.9 tok/s`** (**`ITL95 30.97 ms`!**) | **`1,078.6 tok/s`** (`ITL95 31.28 ms`, `eval-kl` **`96.88%` / `KL=0.0155`**) | **128K `15,257 tok/s`** (`8.38 s`) · **184K `15,103`** (`2.8 ms` TPOT) · **474K HIT `13,573`** (`2.95 ms` TPOT) | **5/5 PASS** (`0` errors) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.11` | **AOT `ZenMoE-SM120` In-Place SwiGLU + `chunk=4096` + `0032` Mamba Prompt-End Ckpt + `0033` Fused QSA Gate + CLOCK-2 FR-Spec + Adaptive DFlash2 (`4,6,8`) + Ring (`0.71 GB`) + `mamba=64`** | **1,700,000** (`3.25× 524K`, `2.16 GiB` free) | **`534.9`** code / **`671.6`** JSON | **Agent `C4` T1 `1,518 ms` (`-32.7%`)** | **`1,177+ tok/s`** (`eval-kl` `96.09%`, `KL=0.0163`) | **`1,096+ tok/s`** | **184K `15,392 tok/s`** (`11.95 s`, **`+28.3%`**!) · **471K HIT `14,686 tok/s`** (`32.11 s`, **`+28.8%`**!) | **5/5 PASS** (`0` errors) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.9` | **Adaptive DFlash2 (`4,6,8`) + Cold-L2 `H=2560`/`M=96..128` `wide_gemm` + Fused TC MoE + Draft FP8 + Dyn FR-Spec (`99,328`) + Ring (`0.71 GB`) + `mamba=64`** (**Full C16!**) | **1,700,000** (`3.25× 524K`, **`3.08 GiB` free**) | **`534.9`** code / **`671.6`** JSON (`1.49 ms` TPOT!) | **`546.4`** (`+14.5%`! `542.2` `T=0.7`, `C8 778.9`) | **`1,177.4 tok/s`** (**`ITL95 31.53 ms`**, `TTFT 274 ms`!) | **`1,096.5 tok/s`** (`C8 T=0.7 766.9`) | **128K `11,937 tok/s`** (**`2.64 ms` TPOT**) · **438K HIT** (`11,373 tok/s`, **`2.66 ms` TPOT = `376 tok/s`!**) | **5/5 PASS** (`R=Red B=Blue`, `0.201 s`) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.8` | **Adaptive DFlash2 (`4,6,8`) + Fused TC MoE + Draft FP8 (`0030/0031`) + Dyn FR-Spec (`99,328`) + Ring (`0.71 GB`) + `mamba=64`** (**Full C16!**) | **1,700,000** (`3.25× 524K`, **`3.09 GiB` free**) | **`534.9`** code / **`632.9`** JSON (**`+27.7%`**!) | `477.0` (`C8 814.5`) | **`1,142.9 tok/s`** (`TTFT 276 ms`, no queue!) | **`1,132.7 tok/s`** (`TTFT 280 ms`, beats NEXTN 256-tok!) | **128K `11,979 tok/s`** (`2.67 ms` TPOT) · **438K HIT** (`11,380 tok/s`, **`2.70 ms` TPOT = `370 tok/s`!**) | **5/5 PASS** (`R=Red B=Blue`, `0.197 s`) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.8` | **Adaptive DFlash2 (`4,6,8`) + Fused TC MoE + Draft FP8 + Dyn FR-Spec + Ring (`0.38 GB`) + `mamba=32`** (`max_req=8`) | **2,000,000** (`3.82× 524K`, **`4.19 GB` avail**) | **`534.9`** code / **`632.9`** JSON | `504.6` (`506.7` `T=0.7`) | `724.5` (`C8 799.3`) | `705.6` (`C8 726.0`) | **128K `11,473`** · **438K HIT** (`11,352 tok/s`, **`2.69 ms` TPOT**) | **5/5 PASS** (`0` errors) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.2` | **Adaptive DFlash2 (`4,6,8`) + CUDA Fusion (`0028`) + Ring (`0.38 GB`) + B12x (`256`)** | **2,000,000–2,147,200** (`3.51 GiB` free, `mamba=32`) | **419.0** code / **399.2** math (**`+16.8%`**) | `434.7` (`T=0.7`) | — (`max_req=8`) | `704.8` (`C8 T=0.7`) | **146K** **`12,606 tok/s`** · **435K HIT** (`11,812 tok/s`, `36.80 s`) | **PASS** (`0` errors) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.1` | **Adaptive DFlash2 (`4,6,8`) + Draft KV Ring (`trtllm_mha`, `0.38 GB`) + B12x (`256`)** | **2,147,200** (`4.10× 524K`, `2.79 GiB` free, `mamba=32`) | **411.4** code / **341.9** math (`+20%`) | `479.4` (`T=0.7`) | — (`max_req=8`) | `611.5` (`C8 T=0.7`) | **146K** **`14,014 tok/s`** · **435K HIT** (`11,759 tok/s`, `36.96 s`) | **PASS** (`0` errors) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.1` | **NEXTN** (3-step, NVFP4 draft KV) + **B12x (`256`)** (`mamba=32`) | **2,079,744** (`3.97× 524K`, `2.29 GiB` free) | **329.3** code / **322.9** math | `413.4` (`T=0.7`) | — (`max_req=8`) | `765.8` (`C8 T=0.7`) | **146K** **`13,645 tok/s`** · **435K HIT** (`11,411 tok/s`) | **PASS** (`0` errors) |
| 1× RTX PRO 6000 (96 GB, 350 W) | `v0.19.1` | **NEXTN** (3-step, NVFP4 draft KV) + **B12x (`256`)** (`mamba=64`, prod default) | **1,714,240** (`3.27× 524K`, `3.01 GiB` free) | **343.1** code / **286.5** math | `414.6` (`T=0.7`) | **1,258.2** (short) / **1,770.0** (long) | **1,045.3–1,589.3 tok/s** | **146K** **`13,656 tok/s`** · **435K HIT** (**`13,344 tok/s`**, `32.57 s`) · **480K HIT** (`11,898 tok/s`) | **5/5 PASS** (`0.114 s`) |

---

## Community Hardware Submissions (PRs Welcome!)

We are actively collecting verified scorecards for:
- **1× NVIDIA RTX PRO 6000D Blackwell (84 GB, 156 SMs)**
- **Google Colab G4 (`1× RTX PRO 6000 96 GB`)**
- **1× / 2× NVIDIA RTX PRO 5000 Blackwell (72 GB / 48 GB)**
- **1× / 2× NVIDIA GeForce RTX 5090 / 5090D (32 GB)**
- **NVIDIA DGX Spark / GB10 (128 GB UMA, `sm_121a`)**

### How to Submit Your Hardware Scorecard in 2 Minutes

```bash
# 1. Run the built-in zero-dependency benchmark + generate SVG & Markdown cards
quasar bench \
  --url http://127.0.0.1:30000 \
  --suite long \
  --out my_bench.json \
  --card my_bench.svg \
  --card-md my_bench.md \
  --gpu-label "1× RTX PRO 6000D (84 GB)" \
  --power-w 350 \
  --kv-pool "1.0M NVFP4" \
  --spec-label "DFlash2 bs=8"

# 2. Share my_bench.svg on X / r/LocalLLaMA or open a PR adding your row from my_bench.md here!
```

### Community Submission — `1× RTX PRO 5000 Blackwell 48 GB · 250 W`

`quasar bench --suite long` on `v0.19.6`, true SSE streaming, `max_tokens=256`, diverse non-repetitive haystacks (`depth=50%`). `doctor` auto-sized this host to tier **`48g`** (`tp=1`, effective VRAM `47.3 GiB`) → `--profile qwen4-35b-1m`, `mem_fraction_static=0.93`, **host-RAM PLE offload**, `mamba=64`, `max_running_requests=16`. Host: **128 GB** physical RAM (`120.7 GiB` visible), 16 cores, Ubuntu 26.04, driver `595.112.07`. `0` runtime errors, `5/5` functional / VL / Anthropic gates PASS.

#### `Qwen4-35B-A3B-NVFP4` (1M context, host-offloaded PLE)

| Hardware | Quasar | Speculative Mode | KV Pool (NVFP4) | C1 (`T=0`) | C4 (`T=0`) | C8 (`T=0`) | C16 (`T=0`) | C16 (`T=0.7`) | Longest Needle HIT | VL 5/5 |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| 1× RTX PRO 5000 (48 GB, 250 W) | `v0.19.6` | **Adaptive DFlash2 (`4,6,8`) + Host PLE Offload + `mamba=64`** | **2,500,000 GPU** (`3.51 GiB` free) | **334.9** agg / **367.5** decode | `606.3` | `1,082.1` | **1,491.5 tok/s** | `1,328.9 tok/s` | **128K** **`18,701 tok/s`** (`6.85 s`) · **389K HIT** (`18,000 tok/s`, `21.60 s`) | **5/5 PASS** |

#### Resource headroom & concurrency (48 GB tier)

| Check | Result |
|---|---|
| Lowest free VRAM across the full `--suite long` run | **`3,590 MiB` (`3.51 GiB`)** — 119 samples @ 2 s; gate `≥1.5 GiB` (2.3× margin) |
| Idle free VRAM after startup | `4,347 MiB` |
| Power peak / mean | `251 W` peak (250 W cap), `0` throttle |
| 16-way concurrent, **unique** 26K-token cold prefills | **`16/16` OK, `0` errors**, `440,730` tok in `19.2 s` (`~22,989 tok/s` aggregate prefill); `mamba_used` peak **`7 / 64`**; `num_queue_reqs` peak `15` |
| VRAM jitter during a 16-way burst | **`4 MiB`** (`44,556` → `44,560 MiB`); `mem_fraction_static=0.93` pre-allocates the pool |
| 129K cold prefill with 6 short requests injected mid-prefill | `6/6` OK, TTFT **`0.23–0.73 s`**, `num_queue_reqs=0` at injection |
| `--hicache-size 32` L2 DRAM + L3 NVMe **with** PLE offload | Stable; host RAM `29 → 59 GB` (`61 GB` still available), free VRAM `3,848 MiB` |
| 146K ctx: cold → L2 hit → **L3 after container restart** | `14.640 s` → **`0.079 s`** → **`0.508 s`** (`3.3 GB`, `4,865` files on NVMe), needle still HIT |

Notes from this run that may be worth folding into the docs:

1. `bench --suite` concurrency stages reuse one prompt, so C2–C16 mostly hit the prefix cache. On this host the 16-way 26K-token stage reports `1.3 s` with a shared prompt vs `19.2 s` with unique prompts (15×). A `--unique-prompt` flag would keep aggregate numbers honest.
2. `quasar top` does not surface mamba slot utilisation — `sglang:mamba_used_tokens` / `mamba_available_tokens` / `mamba_usage` exist only in `/metrics`, yet "does 16-way saturate `mamba=64`?" is the first question 32 GB/48 GB users ask (answer here: **7 / 64**).
3. `bench` defaults to `127.0.0.1:30000` (needs explicit `--url` on other ports), `quasar switch` hard-codes `--restart unless-stopped` with no CLI override, and the documented HiCache example path `/mnt/nvme/quasar-hicache` does not exist by default.
4. Not measured: per-component VRAM split (weights / KV pool / mamba / ring) — `nvidia-smi` only exposes the `44.5 GiB` total; and `--tp 2` (single-GPU host).


---
