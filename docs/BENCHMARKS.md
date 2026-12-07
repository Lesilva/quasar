# Quasar Community Hardware Benchmark Leaderboard

Real, reproducible, gate-verified throughput and long-context needle benchmarks across NVIDIA Blackwell SM12x and multi-GPU hardware.

Every entry requires **0 runtime errors** and a passing `quasar bench` run (`5/5` functional/VL/Anthropic gates + needle HITs).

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
