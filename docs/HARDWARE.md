# Quasar Hardware Support & Multi-GPU Sizing Matrix

Quasar (`v0.14.0+`) automatically detects your NVIDIA GPU hardware via `quasar doctor` and auto-sizes PLE offload, token-embedding offload, Mamba cache slots, concurrency, and `mem_fraction_static` for single- and multi-GPU deployments.

---

## Supported NVIDIA GPUs

| GPU SKU | Arch / SMs | VRAM / BW | `Qwen4-35B-A3B` NVFP4 (`--profile qwen4-35b`) | `Agent-Venus-125B` / `Qwen3.8` (`--profile agent-venus-125b`) | `NemoChonk-Nano-95B` (`--profile mistral5-nano`) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **RTX PRO 6000 / Max-Q** | `sm_120` / 188 | **96 GB** / 1.8 TB/s | **1× GPU**: GPU-resident FP8 PLE, **8.0M KV + `0.18 GB` Adaptive DFlash2 Ring** (`19.6 GiB` free!) | **1× GPU**: PLE + embed offload, **`1.48M KV`** (`agent-venus-125b-512k`) or **`~1.74M KV`** (`agent-venus-125b-high-kv`, `CSF-FW4` + dynamic ViT) | **1× GPU**: GPU-resident `mistral5_mx`, **`~6.5M–7.0M` NVFP4 KV** (`mem=0.935`, `mamba=80`, `1M` ctx, `~4.1 GiB` free) |
| **RTX PRO 6000D** *(Server/Export)* | `sm_120` / 156 | **84 GB** / ~1.57 TB/s | **1× GPU**: **4M–8M NVFP4 KV (`qwen4-35b-8m` = full 8M, ~76.3 GiB total) + `0.18 GB` Adaptive DFlash2 Ring** | **1× GPU**: PLE + embed offload, `mamba=32`, `max_req=12`, **`~750K–1.0M KV`**; or `--tp 2` (168 GB) → **4M+ KV** | **1× GPU**: GPU-resident `mistral5_mx`, **`~3.9M–4.0M` NVFP4 KV** (`mem=0.90`, `mamba=32`, `1M` ctx, `~6.1 GiB` headroom for long-context multimodal) |
| **RTX PRO 5000 72 GB** | `sm_120` / 110 | **72 GB** / 1.34 TB/s | **1× GPU**: GPU-resident FP8 PLE, **~2.5M–3.5M KV + `0.18 GB` Adaptive DFlash2 Ring** | **2× GPU (`--tp 2`, 144 GB)**: **4M+ KV** | **2× GPU (`--tp 2`, 144 GB)**: auto-sized NVFP4 KV, `mamba=64` |
| **RTX PRO 5000 48 GB** | `sm_120` / 110 | **48 GB** / 1.34 TB/s | **1× GPU**: auto host PLE offload (~22 GB weights), **~2.0M–3.0M KV + `0.18 GB` Adaptive DFlash2 Ring** | **2× GPU (`--tp 2`, 96 GB)**: **`~1.7M–2.1M KV`** | **2× GPU (`--tp 2`, 96 GB)**: `~6.5M` NVFP4 KV |
| **RTX 5090 / 5090D** | `sm_120` / 170 | **32 GB** / 1.79 TB/s | **1× GPU**: auto PLE + embed offload, `mamba=32`, `max_req=8`, **~500K–1.0M KV + `0.18 GB` Adaptive DFlash2 Ring** (fits `bs=8`!); or `--tp 2` (64 GB) GPU-PLE | **4× GPU (`--tp 4`, 128 GB)** | **4× GPU (`--tp 4`, 128 GB)** |
| **DGX Spark / GB10** | `sm_121` / 48 | **128 GB UMA** | Build with `QUASAR_CUDA_ARCHS="12.0a;12.1a"`; UMA auto-disables pinned embed offload | **1× UMA**: 128 GB unified | **1× UMA**: `mem=0.88`, `1M` ctx |
| **B200 / B300 / H100 / H200** | `sm_100` / `sm_90` | 80–288 GB | Graceful fallback to upstream SGLang/FlashInfer + Quasar NVFP4 KV & HiCache | Native SM90/SM100 path | Native SM90/SM100 path |

> **Note (`mistral5-nano` on RTX PRO 6000D 84 GB / long-context multimodal):** Starting in `v0.51.0`, Quasar sets `--mem-fraction-static 0.90` by default on the `84g` tier (preserving ~`4.0M` NVFP4 KV tokens and full `1M` context with ~`6.1 GiB` free scratch headroom) and eliminates the redundant `O(N^2)` dense Pixtral SDPA attention mask on single-image vision encoding (`QUASAR_VIT_PER_IMAGE=1`). On earlier releases (`<= v0.50.0`), pass `--mem-fraction-static 0.90` explicitly when serving long-context multimodal requests on 84 GB GPUs.

---

## Quick Commands

```bash
# 1. Inspect live GPU(s), SM12x kernel status, and recommended profiles
quasar doctor

# 2. Simulate another GPU SKU offline (e.g., RTX PRO 6000D 84 GB or 2x RTX PRO 5000 72 GB)
quasar doctor --gpu-tier 84g
quasar doctor --gpu-tier 72g --tp 2

# 3. Deploy with auto hardware detection or explicit GPU tier / TP
./scripts/serve.sh --model qwen38    --model-dir /models/qwen38-nvfp4                  # auto-detects 96g / 84g PRO 6000D
./scripts/serve.sh --model qwen38    --gpu-tier 84g --model-dir /models/qwen38-nvfp4   # explicit RTX PRO 6000D 84 GB
./scripts/serve.sh --model qwen38    --tp 2 --gpus all --model-dir /models/qwen38-nvfp4 # 2x PRO 5000 / 2x PRO 6000D
./scripts/serve.sh --model qwen4-35b --gpu-tier 48g --model-dir /models/qwen4-35b-nvfp4 # RTX PRO 5000 48 GB (auto PLE offload)
./scripts/serve.sh --model qwen4-35b --gpu-tier 32g --model-dir /models/qwen4-35b-nvfp4 # RTX 5090 32 GB

# 4. Run with 1-flag L3 NVMe HiCache persistence (0.898 s 146K cold restore across restarts)
quasar run qwen4-35b-dflash --hicache-nvme /mnt/nvme/quasar-hicache

# 5. Run any generic HuggingFace model (Llama / DeepSeek / Gemma / Qwen3 / BF16 / FP8)
quasar serve --model-path /models/Llama-3.3-70B-Instruct

# 6. Build a multi-arch SM120 + SM121 fatbin (adds GB10 / DGX Spark)
QUASAR_CUDA_ARCHS="12.0a;12.1a" quasar build-kernels
```
