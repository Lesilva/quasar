# Cloud GPU Deployment Matrix (Colab G4 · RunPod · Vast.ai · GHCR)

Deploy **Quasar** on rented or subscription Blackwell GPUs in seconds — no local GPU or local Docker build required. Prebuilt **`ghcr.io/lesilva/quasar:latest`** images ship with CUDA 13.0.3, PyTorch 2.14.1, FlashInfer 0.7.6+, patched SGLang, and dual-arch **`sm_120a + sm_121a`** AOT `qfuse_ext.so` fatbin kernels.

Every path exposes both **OpenAI (`/v1/chat/completions`)** and **Anthropic (`/v1/messages` with native thinking)** endpoints ready for **Claude Code**, **Cursor**, **Cline**, and **Open WebUI**.

| Platform | Recommended GPU | Install Method | Startup Overhead | Best For |
|---|---|---|---|---|
| **Google Colab G4** | **1× RTX PRO 6000 (96 GB)** + 177 GB RAM | [1-Click Notebook](../notebooks/Quasar_Colab_G4.ipynb) (`install-native.sh`) | ~3 min | Google AI Pro / Ultra subscribers (1,000–2,000 monthly compute units) |
| **RunPod** | 1× RTX PRO 6000 / RTX 5090 (32 GB) / 2× 5090 | **Direct GHCR image** (`ghcr.io/lesilva/quasar:latest`) | **~20 s** | Zero-build boot + persistent `/workspace` + HTTPS proxy |
| **Vast.ai** | 1× RTX PRO 6000 / PRO 6000D (84 GB) / RTX 5090 | **Direct GHCR image** (`ghcr.io/lesilva/quasar:latest`) | **~20 s** | Lowest $/hr on-demand Blackwell GPUs |
| **Local Workstation** | PRO 6000 / 6000D / PRO 5000 / 5090 / GB10 | `docker compose up -d` or `quasar switch` | ~40–90 s | Always-on private coding agent + Open WebUI |

---

## 1. Google Colab G4 (`RTX PRO 6000 96 GB`)

Click **Open in Colab** in the [README](../README.md) or follow [docs/COLAB.md](COLAB.md).

- Supports **`Qwen4-35B-A3B` (`8.0M KV + Adaptive DFlash2 Ring 1,028 tok/s` / `DMTP` / `NEXTN`)** and **`Qwen3.8-524K` (`qwen38-flash-next`, `2.15M KV` DFlash2 Ring / `1.71M KV` NEXTN)**.
- Automatically downloads the SHA256-verified prebuilt SM12x `qfuse_ext.so` fatbin in 0.5 s, generates a random `sk-quasar-...` Bearer key, and prints a ready-to-run `quasar connect claude-code` command.

---

## 2. RunPod Zero-Build GHCR Template (1× RTX PRO 6000 or RTX 5090)

1. In RunPod **Deploy a Pod**, set:
   - **Container Image**: `ghcr.io/lesilva/quasar:latest`
   - **Container Disk**: `20 GB` · **Volume Disk**: `100 GB` mounted at `/workspace`
   - **Expose HTTP Ports**: `30000`
   - **Environment Variables**:
     - `QUASAR_API_KEY=sk-quasar-change-me`
     - `FLASHINFER_WORKSPACE_BASE=/workspace/quasar-cache/flashinfer`
     - `TRITON_CACHE_DIR=/workspace/quasar-cache/triton`
     - `SGLANG_DG_CACHE_DIR=/workspace/quasar-cache/deepgemm`
2. Set **Container Start Command** (note the image entrypoint is `quasar`, so override entrypoint to `bash -lc` or pass `run` args directly!):

```text
run qwen4-35b-dflash --models-dir /workspace/models --port 30000 --api-key sk-quasar-change-me
```

*(Swap `qwen4-35b-dflash` for `qwen4-35b-dmtp`, `qwen4-35b-8m`, or `qwen38` at any time.)*

3. Connect **Claude Code** from your laptop directly to the RunPod HTTPS proxy:

```bash
quasar connect claude-code \
  --url "https://<YOUR_POD_ID>-30000.proxy.runpod.net" \
  --api-key "sk-quasar-change-me" \
  --exec
```

> **RTX 5090 (32 GB) & PRO 5000 (48 GB) tip**: `quasar run qwen4-35b-dflash` automatically enables the **`0.18 GB` DFlash2 Draft KV Ring** (`trtllm_mha`, down from `19–38 GB`!), host PLE + embed offload (`mamba=32`), and full `block_size=8` Adaptive DFlash2 with `~500K–1.0M` NVFP4 KV on a single 32 GB RTX 5090 — zero manual flag tuning.
> **Persistent NVMe prefix cache**: Add `--hicache-nvme /workspace/quasar-nvme` to persist KV + Mamba states across pod restarts (`0.898 s` cold restore for 146K tokens!).
> **Built-in Web Playground**: Run `quasar ui --url https://<YOUR_POD_ID>-30000.proxy.runpod.net --api-key sk-quasar-change-me` on your laptop for instant local streaming chat + thinking fold + VL drag-drop + live telemetry.

---

## 3. Vast.ai Zero-Build GHCR Template (1× RTX PRO 6000 / PRO 6000D / RTX 5090)

1. Select **Custom Docker Image**:
   - **Image Path/Tag**: `ghcr.io/lesilva/quasar:latest`
   - **Disk Space**: `≥ 120 GB NVMe` (`≥ 180 GB` for `Qwen3.8`) · **RAM**: `≥ 64 GB`
   - **Docker Options**: `-p 30000:30000 --ipc=host`
   - **On-start Command** (Entrypoint is already `quasar`):

```text
run qwen4-35b-dflash --models-dir /workspace/models --port 30000 --api-key sk-quasar-vast-change-me
```

2. Monitor live throughput & GPU thermals over SSH:

```bash
quasar top --url http://127.0.0.1:30000 --api-key sk-quasar-vast-change-me
```

*(Prefer a bare Ubuntu template without custom Docker image? Run `curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash` instead.)*

---

## 4. Security, Diagnostics & Persistence

- **Always set `--api-key`** when exposing port `30000` over Cloudflare Quick Tunnels, ngrok, RunPod proxies, or public IPs.
- **Persist caches** (`FLASHINFER_WORKSPACE_BASE`, `TRITON_CACHE_DIR`, `SGLANG_DG_CACHE_DIR`) on `/workspace/quasar-cache` (RunPod/Vast) or Google Drive (Colab) so restarts skip autotuning completely.
- **Need help or reporting a bug?** Run `quasar doctor --share` to generate an anonymized Markdown diagnostic block (no hostnames, IPs, paths, or API keys) ready to paste into a GitHub Issue.
