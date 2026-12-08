# Quasar Community Hardware Benchmark Leaderboard

Real, reproducible, gate-verified throughput and long-context needle benchmarks across NVIDIA Blackwell SM12x and multi-GPU hardware.

Every entry requires **0 runtime errors** and a passing `quasar bench` run (`5/5` functional/VL/Anthropic gates + needle HITs).

---

## Verified Four-Way Optimal-Config Head-to-Head (`1× RTX PRO 6000 Blackwell 96 GB · 350 W`, `2026-12-08`)

**Methodology**: True SSE streaming (`quasar bench --suite full --max-tokens 256 --needle-tokens 435000`, `stream: true`, `stream_options: {include_usage: true}`) plus a deterministic 3-prompt C1 suite (`prose`, `coding`, `struct_json`, `T=0`, `max_tokens=256`) on `127.0.0.1:30000`. Every engine ran its **latest `2026-12-08` build** with its **optimal 96 GB RTX PRO 6000 configuration** (`max_running=16`, native `1M` context where supported) on the exact same 350 W GPU:
- **Quasar `v0.19.7`**: `8.0M` GPU NVFP4 KV (`19.75 GB` free), GPU-resident FP8 PLE, Adaptive DFlash2 (`4,6,8`) + `0.18 GB` Ring + `0030` DFlash2 online rowwise-FP8 + `DP4A T<=12` + B12x + `0029` 1M FP4 QSA + 96K FR-Spec.
- **Basalt `main` (`b22da87`, +299 commits after `v0.7.1`, compiled SM120a)**: `--max-context 1048576 --max-running 16 --ple-io ram --vision dynamic` (DFlash2 `spec=8`), tested with BOTH `--kv int8` (`elastic_kv_ceiling=7.89M`) and `--kv nvfp4` (`elastic_kv_ceiling=13.22M`).
- **Upstream SGLang `main` (`nightly-dev-cu13-20261208-51d9f3de`)**: Official RTX PRO 6000 cookbook (`fp8_e4m3` KV, `NEXTN` 3-step, GPU PLE, `flashinfer` linear-attn). *(Note: on SM120, upstream `main` currently crashes on `--qsa-indexer-dtype fp8_e4m3`, `--kv-cache-dtype nvfp4`, `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`, and `DFLASH` `bs=8`/`bs=4`.)*

| Metric (True SSE Streaming, `max_tokens=256`) | Upstream SGLang `main` (`51d9f3de`, `fp8`+`NEXTN`) | Basalt `main` `b22da87` (`--kv int8`, `1M`, `ple-io=ram`) | Basalt `main` `b22da87` (`--kv nvfp4`, `1M`, `ple-io=ram`) | **Quasar `v0.19.7`** (`8.0M` NVFP4 KV + Ring + `0030` Draft FP8) | Quasar vs Basalt `main` (`int8` / `nvfp4`) |
|---|---:|---:|---:|---:|---|
| **Functional/VL/Anthropic Gates** | `4/5` (**FAIL** Anthropic) | **`5/5` PASS** | **`5/5` PASS** | **`5/5` PASS** | Tie (both beat SGLang `main`) |
| **Warm Startup / GPU KV Pool** | `140 s` / `2.34M` (`fp8`) | **`15 s`** / `7.89M` (RAM PLE) | **`13 s`** / **`13.22M`** (RAM PLE) | `24.2 s` engine (`36 s` warm container) / `8.00M` (GPU PLE, `19.8 GB` free) | Basalt `2.4–2.8×` boot & larger elastic KV via RAM PLE; Quasar `3.9×` boot & `3.4×` KV vs SGLang |
| **Deterministic C1 3-Prompt Avg** (`prose`/`code`/`json`) | `262.4` (`220`/`252`/`315`) | **`821.4`** (`474`/`918`/`1,072`) | `693.5` (`504`/`643`/`934`) | `595.9–616.2` (`350`/`554`/`885–956`; **`678`** code w/ 248K head) | Basalt `int8` **`+33%`** C1 avg; Quasar **`2.3×`** SGLang |
| **Bench C1 `T=0.0` Decode / ITL95** | `234.4` (`9.45 ms`) | `526.9` (**`4.79 ms`**) | `506.3` (**`4.76 ms`**) | **`631.7 tok/s`** (`5.86 ms`) | Basalt `-1.1 ms` step; Quasar **`2.7×`** SGLang |
| **C2 `T=0.0` Agg / TTFT p50** | `305.5` (`547.1 ms`) | `651.1` (`66.7 ms`) | `649.7` (`67.4 ms`) | **`658.6 tok/s`** (`68.0 ms`) | **Quasar `+1.2%`** |
| **C4 `T=0.0` Agg / TTFT p50** | `582.4` (`328.1 ms`) | `957.9` (`146.2 ms`) | `931.7` (`159.4 ms`) | **`1,086.0 tok/s` (`67.3 ms`)** | **Quasar `+13.4%–+16.6%`** (`2.2×–2.4×` lower TTFT) |
| **C8 `T=0.0` Agg / TTFT p50** | `1,104.6` (`61.2 ms`) | `1,303.2` (`281.4 ms`) | `1,322.4` (`286.6 ms`) | **`1,503.4 tok/s` (`91.4 ms`)** | **Quasar `+13.7%–+15.4%`** (`3.1×` lower TTFT) |
| **C16 `T=0.0` Agg / TTFT / TPOT** | `1,421.7` (`492.6 ms` / `8.87 ms`) | `1,737.2` (`556.8 ms` / `6.39 ms`) | `1,718.9` (`554.6 ms` / `6.66 ms`) | **`2,394.3 tok/s` (`138.9 ms` / `5.61 ms`)** | **Quasar `+37.8%–+39.3%`** (`4.0×` lower TTFT, lower TPOT!) |
| **C4 `T=0.7` Agg / TTFT p50** | `659.2` (`37.0 ms`) | `888.5` (`145.6 ms`) | **`895.7`** (`152.6 ms`) | `892.9 tok/s` (**`93.3 ms`**) | Tie (`+0.5%` vs `int8`, `1.6×` lower TTFT) |
| **C8 `T=0.7` Agg / TTFT p50** | `1,073.6` (`61.4 ms`) | `1,275.6` (`299.5 ms`) | `1,241.4` (`277.7 ms`) | **`1,454.6 tok/s` (`92.6 ms`)** | **Quasar `+14.0%–+17.2%`** (`3.0×–3.2×` lower TTFT) |
| **C16 `T=0.7` Agg / TTFT / TPOT** | `1,433.3` (`593.5 ms` / `8.45 ms`) | `1,706.3` (`557.6 ms` / `6.63 ms`) | `1,678.1` (`563.6 ms` / `6.82 ms`) | **`2,188.6 tok/s` (`129.8 ms` / `6.18 ms`)** | **Quasar `+28.3%–+30.4%`** (`4.3×` lower TTFT, lower TPOT!) |
| **128K Diverse Needle (True TTFT)** | `7,886 tok/s` (`16.24 s`, HIT) | `29,549 tok/s` (`4.33 s`, HIT) | **`31,697 tok/s` (`4.04 s`, HIT)** | `29,014 tok/s` (`4.42 s`, HIT; `29,548` w/ FP8-PV) | Basalt `nvfp4` **`+9.2%`** (tied w/ `int8`) |
| **438K Diverse Needle (True TTFT)** | `17,624 tok/s` (`24.84 s`, HIT) | `24,526 tok/s` (`17.85 s`, HIT) | **`26,351 tok/s` (`16.61 s`, HIT)** | `25,177 tok/s` (`17.40 s`, HIT; `25,694` w/ FP8-PV) | Basalt `nvfp4` **`+4.7%`**; Quasar **`+2.7%–+4.8%`** vs `int8` |

> **Honest Takeaway**: Even against today's **`Basalt main` (`b22da87`, +299 commits)** at its optimal 96 GB 1M-ctx config (`--max-running 16 --ple-io ram`), the strengths are crystal clear: **Basalt** wins **single-user C1 decode (`821` vs `600 tok/s` avg)**, **cold startup (`13–15 s` vs `24.2 s` engine / `36 s` warm container)**, **4-bit elastic KV ceiling (`13.2M` via RAM-offloaded PLE)**, and **128K/438K `--kv nvfp4` prefill (`+4.7%–+9.2%`)**. **Quasar `v0.19.7`** decisively dominates **Upstream SGLang `main` (`2.3×` C1, `+53%–+68%` C16, `3.4×` KV, `3.9×` boot, zero SM120 crashes)**, and decisively leads **Basalt `main`** at **multi-agent concurrency (`C4–C16`: `+13%–+39%` higher throughput, `2.2×–4.3×` lower TTFT, and lower per-request TPOT/ITL95 at C16)**, **native HF safetensors** (zero `.basalt` conversion), **multi-GPU `TP > 1` (`qf_moe_tc`)**, and **coexisting `0.18 GB` Draft KV Ring + L2 DRAM / L3 NVMe `fast_file` persistence**.

---

## `v0.19.5` & `v0.19.6` Engine Microbenchmarks & Live Verification (`1× RTX PRO 6000 Blackwell · 350 W`)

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
