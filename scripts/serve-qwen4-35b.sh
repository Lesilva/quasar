#!/usr/bin/env bash
# Quasar v0.5.0 launch for Qwen4-35B-A3B-NVFP4 (official RadixArk or any uncensored drop-in)
# on 1x RTX PRO 6000 Blackwell 96 GB (SM120, 350 W), native 1M context, GPU-resident FP8 PLE.
set -euo pipefail

IMAGE="${IMAGE:-quasar:0.5.0-sm120}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the local Qwen4-35B-A3B NVFP4 checkpoint directory}"
CACHE_DIR="${CACHE_DIR:-/var/cache/quasar}"
PORT="${PORT:-30000}"
NAME="${NAME:-quasar-qwen4-35b}"
MEM_FRACTION="${MEM_FRACTION:-0.930}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-2048}"
QSA_INDEXER_DTYPE="${QSA_INDEXER_DTYPE:-fp8_e4m3}"
PLE_RESIDENT="${PLE_RESIDENT:-1}"

mkdir -p "${CACHE_DIR}"

EXTRA_ARGS=()
if [[ -n "${PREFILL_GRAPH_BS}" ]]; then
  read -r -a _pbs <<< "${PREFILL_GRAPH_BS}"
  EXTRA_ARGS+=(--prefill-cuda-graph-bs "${_pbs[@]}")
fi
if [[ "${PLE_RESIDENT}" == "1" ]]; then
  EXTRA_ARGS+=(--ple-resident)
else
  EXTRA_ARGS+=(--no-ple-resident)
fi

docker run -d --name "${NAME}" --restart no \
  --gpus device=0 --network host --ipc host --ulimit memlock=-1:-1 \
  --security-opt label=disable --memory 78g --user 0:0 \
  --health-cmd "/opt/quasar/.venv/bin/python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=3)\"" \
  --health-interval=30s --health-timeout=5s --health-start-period=900s --health-retries=3 \
  -e XDG_CACHE_HOME=/cache \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -e TILELANG_CACHE_DIR=/cache/tilelang \
  -e HF_HOME=/cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  -e QUASAR_MOE=1 \
  -e QUASAR_MOE_MAX_T=8 \
  -e QUASAR_MOE_TC_MIN_T=9 \
  -e QUASAR_MOE_TC_MAX_T=64 \
  -e QUASAR_PREFILL_HC_FP8=1 \
  -e QUASAR_REASONING_EOS_GUARD=1 \
  -e QUASAR_ONLINE_FP8=1 \
  -e QUASAR_WIDE_LMHEAD=1 \
  -e QUASAR_WIDE_FP8LIN=1 \
  -e QUASAR_HC_WIDE=1 \
  -e QUASAR_MC_TOPK=1 \
  -e QUASAR_FUSED_DRAFT_SAMPLE=0 \
  -e QUASAR_QSA_NVFP4_KV=1 \
  -e SGLANG_QSA_NVFP4_KV=1 \
  -e SGLANG_SM120_ONLINE_MXFP8=true \
  -e SGLANG_FP8_W8A16_GEMV=1 \
  -e SGLANG_TRITON_PDL=1 \
  -e FLASHINFER_GDN_FP16_ACCUM_MMA=1 \
  -e FLASHINFER_GDN_WY_STRIDED_QKV=1 \
  -e SGLANG_QSA_META_PAGE_PARALLEL=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "${MODEL_DIR}:/models/nvfp4:ro" \
  -v "${CACHE_DIR}:/cache" \
  "${IMAGE}" serve \
  --profile qwen4-35b-1m \
  --model-path /models/nvfp4 \
  --port "${PORT}" \
  --kv-cache-dtype nvfp4 \
  --qsa-indexer-dtype "${QSA_INDEXER_DTYPE}" \
  --mem-fraction-static "${MEM_FRACTION}" \
  "${EXTRA_ARGS[@]}" \
  -- \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --enable-metrics --enable-cache-report --watchdog-timeout 600 \
  --default-chat-template-kwargs '{"reasoning_effort":"medium"}'
