#!/usr/bin/env bash
# Reference Quasar production launch for 1x RTX PRO 6000 Blackwell 96 GB (SM120, 350 W).
set -euo pipefail

IMAGE="${IMAGE:-quasar:0.2.1-sm120}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the local model checkpoint directory}"
CACHE_DIR="${CACHE_DIR:-/var/cache/quasar}"
PORT="${PORT:-30000}"
NAME="${NAME:-quasar-pro6000}"

mkdir -p "${CACHE_DIR}"

docker run -d --name "${NAME}" --restart unless-stopped \
  --gpus device=0 --network host --ipc host --ulimit memlock=-1:-1 \
  --memory 78g --user 0:0 \
  --health-cmd "/opt/quasar/.venv/bin/python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=3)\"" \
  --health-interval=30s --health-timeout=5s --health-start-period=900s --health-retries=3 \
  -e XDG_CACHE_HOME=/cache \
  -e QUASAR_MOE=1 \
  -e QUASAR_MOE_TC_MAX_T=64 \
  -e QUASAR_PREFILL_HC_FP8=1 \
  -e QUASAR_REASONING_EOS_GUARD=1 \
  -e SGLANG_QSA_NVFP4_KV=1 \
  -e SGLANG_SM120_ONLINE_MXFP8=true \
  -e SGLANG_TRITON_PDL=1 \
  -e FLASHINFER_GDN_FP16_ACCUM_MMA=1 \
  -e FLASHINFER_GDN_WY_STRIDED_QKV=1 \
  -e SGLANG_QSA_META_PAGE_PARALLEL=1 \
  -v "${MODEL_DIR}:/models/nvfp4:ro" \
  -v "${CACHE_DIR}:/cache" \
  "${IMAGE}" serve \
  --model-path /models/nvfp4 \
  --port "${PORT}" \
  --kv-cache-dtype nvfp4 \
  --max-total-tokens 1650000 \
  --context-length 524288 \
  -- \
  --json-model-override-args '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'
