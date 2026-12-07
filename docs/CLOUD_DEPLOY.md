# Cloud GPU Deployment Matrix (Colab G4 · RunPod · Vast.ai · Bare-Metal)

Deploy **Quasar** on rented or subscription Blackwell GPUs in minutes — no local GPU required. Every path exposes both **OpenAI (`/v1/chat/completions`)** and **Anthropic (`/v1/messages` with native thinking)** endpoints ready for **Claude Code**, **Cursor**, **Cline**, and **Open WebUI**.

| Platform | Recommended GPU | Install Method | Cold Start | Best For |
|---|---|---|---|---|
| **Google Colab G4** | **1× RTX PRO 6000 (96 GB)** + 177 GB RAM | [1-Click Notebook](../notebooks/Quasar_Colab_G4.ipynb) (`install-native.sh`) | ~3–5 min | Google AI Pro / Ultra subscribers (1,000–2,000 monthly compute units) |
| **RunPod** | 1× RTX PRO 6000 / RTX 5090 (32 GB) / 2× 5090 | Native installer or Docker image | ~3–5 min | Persistent volume + stable HTTPS proxy (`https://<pod-id>-30000.proxy.runpod.net`) |
| **Vast.ai** | 1× RTX PRO 6000 / PRO 6000D (84 GB) / RTX 5090 | Native installer (`install-native.sh`) | ~3–5 min | Lowest $/hr on-demand Blackwell GPUs |
| **Local Workstation** | PRO 6000 / 6000D / PRO 5000 / 5090 / GB10 | `docker compose up -d` or `quasar run` | ~40–90 s | Always-on private coding agent + Open WebUI |

---

## 1. Google Colab G4 (`RTX PRO 6000 96 GB`)

Click **Open in Colab** in the [README](../README.md) or follow [docs/COLAB.md](COLAB.md).

- Supports **`Qwen4-35B-A3B` (`DMTP` / `DFlash2` / `NEXTN` / `8M KV`)** and **`Qwen3.8-524K` (`qwen38-flash-next`, 1.71M KV)**.
- Automatically downloads the prebuilt SM120 `qfuse_ext.so` binary in 0.5 s, generates a random `sk-quasar-...` Bearer key, and prints a ready-to-run `quasar connect claude-code` command.

---

## 2. RunPod Template (1× RTX PRO 6000 96 GB or RTX 5090 32 GB)

1. Create a Pod with **PyTorch 2.4+ / Ubuntu 22.04 or 24.04** base image, **Container Disk ≥ 40 GB**, **Volume Disk ≥ 100 GB** mounted at `/workspace`, and **Expose HTTP Port `30000`**.
2. Set the **Docker Start Command** (or paste into the Web Terminal):

```bash
bash -lc '
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
export PATH="/opt/quasar/.venv/bin:$PATH"
export QUASAR_API_KEY="${QUASAR_API_KEY:-sk-quasar-$(openssl rand -hex 12)}"
echo "=== Quasar API Key: $QUASAR_API_KEY ==="
# Pick one preset: qwen4-35b-dmtp | qwen4-35b-dflash | qwen4-35b-8m | qwen38
quasar run qwen4-35b-dmtp \
  --models-dir /workspace/models \
  --port 30000 \
  --api-key "$QUASAR_API_KEY"
'
```

3. Connect **Claude Code** from your laptop directly to the RunPod HTTPS proxy:

```bash
quasar connect claude-code \
  --url "https://<YOUR_POD_ID>-30000.proxy.runpod.net" \
  --api-key "<YOUR_QUASAR_API_KEY>" \
  --exec
```

> **RTX 5090 (32 GB) tip**: `quasar run qwen4-35b` automatically detects 32 GB VRAM via `quasar doctor` and enables host PLE + token-embedding offload (`mamba=32`, `~500K–1.0M` NVFP4 KV) with zero manual flag tuning.

---

## 3. Vast.ai Template (1× RTX PRO 6000 / PRO 6000D / RTX 5090)

1. Choose an Ubuntu CUDA 12.8/13.0 instance with **≥ 120 GB NVMe disk** (≥ 180 GB for `Qwen3.8`), **≥ 64 GB host RAM**, and map TCP port **`30000`**.
2. Put this in **On-start Script**:

```bash
#!/usr/bin/env bash
set -euo pipefail
curl -fsSL https://raw.githubusercontent.com/Lesilva/quasar/main/scripts/install-native.sh | bash
export PATH="/opt/quasar/.venv/bin:$PATH"
export QUASAR_API_KEY="${QUASAR_API_KEY:-sk-quasar-vast-change-me}"
nohup /opt/quasar/.venv/bin/quasar run qwen4-35b-dflash \
  --models-dir /workspace/models \
  --port 30000 \
  --api-key "$QUASAR_API_KEY" \
  >/var/log/quasar.log 2>&1 &
```

3. Monitor live throughput & GPU thermals over SSH:

```bash
/opt/quasar/.venv/bin/quasar top --url http://127.0.0.1:30000 --api-key "$QUASAR_API_KEY"
```

---

## 4. Security & Persistence Best Practices

- **Always set `--api-key`** when exposing port `30000` over Cloudflare Quick Tunnels, ngrok, RunPod proxies, or public IPs.
- **Persist caches** (`FLASHINFER_WORKSPACE_BASE`, `TRITON_CACHE_DIR`, `SGLANG_DG_CACHE_DIR`) on `/workspace/quasar-cache` (RunPod/Vast) or Google Drive (Colab) so restarts skip autotuning completely.
- **Fast Cold-Disk Startup (`0018`)** is enabled automatically on local NVMe disks (skipped automatically on NFS/FUSE mounts).
