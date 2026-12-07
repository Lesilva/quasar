# 1-Click Deployment on Google Colab G4 (RTX PRO 6000 96 GB)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lesilva/quasar/blob/main/notebooks/Quasar_Colab_G4.ipynb)

Google Colab's **G4** runtime provides a full **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, `sm_120`)** with **~177 GB system RAM**, **~235 GB SSD**, and **NVIDIA 580.x (CUDA 13.0)** drivers — the exact silicon Quasar's SM120 kernels are built for.

---

## Why Colab G4 + Quasar?

| Resource | Colab G4 (`RTX PRO 6000`) | What It Unlocks with Quasar |
|---|---|---|
| **GPU** | 96 GB GDDR7 (`sm_120`, 95.6 GB usable) | Full SM120 fast path: FP4 Tensor-Core MoE, Rowwise-FP8 HC boundary fusion, in-place NVFP4 QSA decode, DFlash2 |
| **System RAM** | ~177 GB High-RAM | `Qwen4-35B` + **64 GB Host-RAM L2 NVFP4 HiCache** (`+8M+` L2 KV tokens!) or `Qwen3.8` PLE offload with 100+ GB spare |
| **Local SSD** | ~235 GB (~200 GB free) | Fits `Qwen4-35B-A3B-NVFP4` (~43 GB, ~1 min download on GCP) or `Qwen3.8-Flash-Next-NVFP4` (~120 GB) |
| **Compute Units** | ~8.7–11 CU/hr *(cheaper than H100's 15–20+ CU/hr!)* | **Google AI Ultra** (2,000 CU/mo + 24h background) ≈ **180–230 hrs/mo**; **Google AI Pro** (200 CU/mo) ≈ **18–23 hrs/mo** |

---

## How Zero-Docker Native Install Works

Because Colab runs inside a sandboxed container without Docker, Quasar ships:
1. **`scripts/install-native.sh`**: creates an isolated Python 3.12 virtualenv at `/opt/quasar/.venv` via `uv`, fetches pinned `sglang@3f85a4d3`, applies all 29 verified SM12x patches, installs `PyTorch 2.14.1+cu130` + `FlashInfer 0.7.6.post1` + `flashinfer-jit-cache`, and downloads the prebuilt dual-arch `sm_120a+sm_121a` `qfuse_ext.so` binary directly from GitHub Releases (SHA256-verified in ~0.5 s — no slow `nvcc` compilation needed!).
2. **`notebooks/Quasar_Colab_G4.ipynb`**: interactive 5-cell notebook with form dropdowns to pick your model (`Qwen4-35B 8M KV + Adaptive DFlash2 Ring 1,028 tok/s`, `DMTP`, `NEXTN`, or `Qwen3.8-524K`), optional `32–64 GB` Host-RAM / NVMe HiCache (`--hicache-nvme`), optional Google Drive autotune cache persistence (~200 MB), and an authenticated **Cloudflare Quick Tunnel** (`https://xxxx.trycloudflare.com/v1`) secured with an auto-generated Bearer API key (`sk-quasar-...`).

> **Non-G4 fallback**: If you connect an `A100 80 GB` or `H100 80 GB` runtime instead of `G4`, `quasar doctor` and `quasar serve` automatically detect the architecture and fall back cleanly to upstream SGLang/FlashInfer backends.

---

## Standalone Bare-Metal / RunPod / Vast.ai Install (No Docker)

The exact same installer works on any Ubuntu GPU VM without Docker:

```bash
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
quasar doctor
quasar serve --profile qwen4-35b-1m --model-path /path/to/qwen4-35b-a3b-nvfp4 --served-model-name qwen4-35b-a3b
```

---

## Important Colab Tips

- **Protect your tunnel**: Never share your auto-generated `sk-quasar-...` API key publicly.
- **Stop burning Compute Units**: When finished, run Cell 5 with `STOP_SERVER = True` and click **Runtime → Disconnect and delete runtime**.
- **Personal use**: Follow Google Colab's Terms of Service (personal research, development, and coding agents; not commercial multi-tenant API hosting).
