#!/usr/bin/env bash
# Unified Quasar deployment script for NVIDIA Blackwell SM12x GPUs
# (RTX PRO 6000 96 GB, RTX PRO 6000D 84 GB, RTX PRO 5000 72/48 GB, RTX 5090 32 GB, multi-GPU --tp N).
# Supports switching between Qwen3.8 Flash-Next (524K YaRN, 1.71M KV on 96G / ~850K on 84G PRO 6000D)
# and Qwen4-35B-A3B (Native 1M/8M) via --model / --profile, plus NEXTN / DFlash2 & Host-RAM NVFP4 HiCache.
set -euo pipefail

IMAGE="${IMAGE:-ghcr.io/lesilva/quasar:latest}"
PROFILE="${PROFILE:-auto}"
GPU_TIER="${GPU_TIER:-auto}"
TP_SIZE="${TP_SIZE:-1}"
GPUS="${GPUS:-}"
MODEL_DIR="${MODEL_DIR:-}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:-}"
SPEC_ALGO="${SPEC_ALGO:-nextn}"
DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-}"
CACHE_DIR="${CACHE_DIR:-/var/cache/quasar}"
TOKEN_MAP="${TOKEN_MAP:-}"
PORT="${PORT:-30000}"
NAME="${NAME:-}"
MEM_FRACTION="${MEM_FRACTION:-}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-}"
PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-}"
QSA_INDEXER_DTYPE="${QSA_INDEXER_DTYPE:-fp8_e4m3}"
PLE_RESIDENT="${PLE_RESIDENT:-}"
TOKEN_EMBED_OFFLOAD="${TOKEN_EMBED_OFFLOAD:-}"
HICACHE_SIZE="${HICACHE_SIZE:-}"
DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-}"
RESTART_POLICY="${RESTART_POLICY:-unless-stopped}"
REASONING_EFFORT="${REASONING_EFFORT:-medium}"
DRY_RUN=0
EXTRA_SGLANG_ARGS=()

usage() {
  cat <<'EOF'
Usage: serve-pro6000.sh [OPTIONS] [-- EXTRA_SGLANG_ARGS...]

Select model via --model / --profile (or PROFILE env var):
  --model, --profile   auto | qwen38 | qwen38-512k | qwen4-35b | qwen4-35b-1m | qwen4-35b-8m  (default: auto)
  --gpu-tier TIER      auto | 96g | 84g | 72g | 48g | 32g | uma128g | sm100 | sm90  (default: auto; 84g=PRO 6000D)
  --tp N               Tensor-parallel GPU count (default: 1)
  --gpus SPEC          Docker --gpus argument (default: device=0 for tp=1, all for tp>1)
  --model-dir DIR      Local model checkpoint directory (or MODEL_DIR env var)
  --cache-dir DIR      Persistent FlashInfer/TileLang cache dir (default: /var/cache/quasar)
  --image IMG          Docker image tag (default: ghcr.io/lesilva/quasar:latest)
  --name NAME          Container name (default: quasar-qwen38 / quasar-qwen4-35b / quasar-pro6000)
  --port PORT          HTTP port (default: 30000)
  --served-model-name  Exposed OpenAI/Anthropic model ID (default: qwen38-flash-next / qwen4-35b-a3b)
  --mem-fraction VAL   Override --mem-fraction-static (default: auto-sized per GPU tier)
  --token-map FILE     Optional FR-Spec token-map .pt file (e.g. mixed-96k.pt)
  --spec-algo ALGO     Speculative decoding: nextn (default) | dflash | none
  --draft-model-dir D  Local DFlash2 draft checkpoint directory (when --spec-algo dflash)
  --dflash-block-size  Override DFlash2 block size (default: 8 for qwen4-35b, 4 for qwen38)
  --ple-resident       Force GPU-resident PLE embedding (default on for qwen4-35b)
  --ple-offload        Force host-RAM offloaded PLE embedding (default on for qwen38)
  --token-embed-offload / --no-token-embed-offload  Control BF16 embed_tokens pinned host offload (default on for qwen38)
  --hicache-size GB    Optional Host-RAM L2 NVFP4 KV HiCache size in GB (e.g. 16 or 48)
  --draft-kv-dtype DT  Override NEXTN/DFlash draft KV cache dtype (default: fp8_e4m3 / bf16)
  --restart POLICY     Docker restart policy (default: unless-stopped)
  --dry-run            Print resolved docker run command without executing
  -h, --help           Show this help

Examples:
  ./scripts/serve-pro6000.sh --model qwen38 --model-dir /models/qwen38-nvfp4
  ./scripts/serve-pro6000.sh --model qwen4-35b --model-dir /models/qwen4-35b-a3b-nvfp4
  ./scripts/serve-pro6000.sh --model auto --model-dir /models/any-qwen-checkpoint
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--profile) PROFILE="$2"; shift 2 ;;
    --gpu-tier) GPU_TIER="$2"; shift 2 ;;
    --tp) TP_SIZE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --served-model-name) SERVED_MODEL_NAME="$2"; shift 2 ;;
    --mem-fraction) MEM_FRACTION="$2"; shift 2 ;;
    --token-map) TOKEN_MAP="$2"; shift 2 ;;
    --spec-algo) SPEC_ALGO="$2"; shift 2 ;;
    --draft-model-dir) DRAFT_MODEL_DIR="$2"; shift 2 ;;
    --dflash-block-size) DFLASH_BLOCK_SIZE="$2"; shift 2 ;;
    --qsa-indexer-dtype) QSA_INDEXER_DTYPE="$2"; shift 2 ;;
    --prefill-graph-bs) PREFILL_GRAPH_BS="$2"; shift 2 ;;
    --ple-resident) PLE_RESIDENT="1"; shift ;;
    --ple-offload) PLE_RESIDENT="0"; shift ;;
    --token-embed-offload) TOKEN_EMBED_OFFLOAD="1"; shift ;;
    --no-token-embed-offload) TOKEN_EMBED_OFFLOAD="0"; shift ;;
    --hicache-size) HICACHE_SIZE="$2"; shift 2 ;;
    --draft-kv-dtype) DRAFT_KV_DTYPE="$2"; shift 2 ;;
    --restart) RESTART_POLICY="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_SGLANG_ARGS+=("$@"); break ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${PROFILE}" in
  qwen38|qwen38-512k)
    RESOLVED_PROFILE="qwen38-512k"
    NAME="${NAME:-quasar-qwen38}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen38-flash-next}"
    ;;
  agent-venus|agent-venus-125b|agent-venus-125b-256k)
    RESOLVED_PROFILE="agent-venus-125b"
    NAME="${NAME:-quasar-agent-venus-125b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-agent-venus-125b}"
    PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-512,1024,2048,4096}"
    ;;
  agent-venus-125b-512k)
    RESOLVED_PROFILE="agent-venus-125b-512k"
    NAME="${NAME:-quasar-agent-venus-125b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-agent-venus-125b}"
    PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-512,1024,2048,4096}"
    ;;
  agent-venus-35b|agent-venus-35b-1m)
    RESOLVED_PROFILE="agent-venus-35b"
    NAME="${NAME:-quasar-agent-venus-35b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-agent-venus-35b}"
    ;;
  agent-venus-35b-8m)
    RESOLVED_PROFILE="agent-venus-35b-8m"
    NAME="${NAME:-quasar-agent-venus-35b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-agent-venus-35b}"
    ;;
  qwen4|qwen4-35b|qwen4-35b-1m)
    RESOLVED_PROFILE="qwen4-35b-1m"
    NAME="${NAME:-quasar-qwen4-35b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
    ;;
  qwen4-8m|qwen4-35b-8m)
    RESOLVED_PROFILE="qwen4-35b-8m"
    NAME="${NAME:-quasar-qwen4-35b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
    ;;
  auto)
    RESOLVED_PROFILE="auto"
    NAME="${NAME:-quasar-pro6000}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-quasar-model}"
    ;;
  *)
    echo "Unsupported --model/--profile: ${PROFILE} (expected auto | qwen38 | agent-venus-125b | agent-venus-35b | qwen4-35b | qwen4-35b-8m)" >&2
    exit 2
    ;;
esac
PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-2048}"

if [[ -z "${GPUS}" ]]; then
  if [[ "${TP_SIZE}" -gt 1 ]]; then
    GPUS="all"
  else
    GPUS="device=0"
  fi
fi

: "${MODEL_DIR:?Set --model-dir DIR (or MODEL_DIR env var) to the local model checkpoint directory}"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${CACHE_DIR}"
fi

EXTRA_MOUNTS=()
QUASAR_ARGS=(
  serve
  --profile "${RESOLVED_PROFILE}"
  --gpu-tier "${GPU_TIER}"
  --tp "${TP_SIZE}"
  --model-path /models/nvfp4
  --port "${PORT}"
  --kv-cache-dtype nvfp4
  --qsa-indexer-dtype "${QSA_INDEXER_DTYPE}"
  --spec-algo "${SPEC_ALGO}"
)

if [[ "${SPEC_ALGO}" == "dflash" ]]; then
  : "${DRAFT_MODEL_DIR:?Set --draft-model-dir DIR when using --spec-algo dflash}"
  EXTRA_MOUNTS+=(-v "${DRAFT_MODEL_DIR}:/models/draft:ro")
  QUASAR_ARGS+=(--draft-model-path /models/draft)
  if [[ -n "${DFLASH_BLOCK_SIZE}" ]]; then
    QUASAR_ARGS+=(--dflash-block-size "${DFLASH_BLOCK_SIZE}")
  fi
fi

if [[ -n "${MEM_FRACTION}" ]]; then
  QUASAR_ARGS+=(--mem-fraction-static "${MEM_FRACTION}")
fi
if [[ "${PLE_RESIDENT}" == "1" ]]; then
  QUASAR_ARGS+=(--ple-resident)
elif [[ "${PLE_RESIDENT}" == "0" ]]; then
  QUASAR_ARGS+=(--no-ple-resident)
fi
if [[ "${TOKEN_EMBED_OFFLOAD}" == "1" ]]; then
  QUASAR_ARGS+=(--ple-offload-token-embedding)
elif [[ "${TOKEN_EMBED_OFFLOAD}" == "0" ]]; then
  QUASAR_ARGS+=(--no-ple-offload-token-embedding)
fi
if [[ -n "${HICACHE_SIZE}" ]]; then
  QUASAR_ARGS+=(--hicache-size "${HICACHE_SIZE}")
fi
if [[ -n "${DRAFT_KV_DTYPE}" ]]; then
  QUASAR_ARGS+=(--draft-kv-cache-dtype "${DRAFT_KV_DTYPE}")
fi
if [[ -n "${PREFILL_GRAPH_BS}" ]]; then
  read -r -a _pbs <<< "${PREFILL_GRAPH_BS}"
  QUASAR_ARGS+=(--prefill-cuda-graph-bs "${_pbs[@]}")
fi

SGLANG_ARGS=(
  --served-model-name "${SERVED_MODEL_NAME}"
  --enable-metrics --enable-cache-report --watchdog-timeout 600
  --default-chat-template-kwargs "{\"reasoning_effort\":\"${REASONING_EFFORT}\"}"
)
if [[ -n "${TOKEN_MAP}" ]]; then
  EXTRA_MOUNTS+=(-v "${TOKEN_MAP}:/experiment-maps/token-map.pt:ro")
  SGLANG_ARGS+=(--speculative-token-map /experiment-maps/token-map.pt)
fi
if [[ ${#EXTRA_SGLANG_ARGS[@]} -gt 0 ]]; then
  SGLANG_ARGS+=("${EXTRA_SGLANG_ARGS[@]}")
fi

DOCKER_CMD=(
  docker run -d --name "${NAME}" --restart "${RESTART_POLICY}"
  --gpus "${GPUS}" --network host --ipc host --ulimit memlock=-1:-1
  --security-opt label=disable --memory 78g --user 0:0
  --health-cmd "/opt/quasar/.venv/bin/python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=3)\""
  --health-interval=30s --health-timeout=5s --health-start-period=900s --health-retries=3
  -e XDG_CACHE_HOME=/cache
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer
  -e TILELANG_CACHE_DIR=/cache/tilelang
  -e HF_HOME=/cache/huggingface
  -e HF_HUB_OFFLINE=1
  -e QUASAR_MOE=1
  -e QUASAR_MOE_MAX_T=8
  -e QUASAR_MOE_TC_MIN_T=9
  -e QUASAR_MOE_TC_MAX_T=64
  -e QUASAR_PREFILL_HC_FP8=1
  -e QUASAR_REASONING_EOS_GUARD=1
  -e QUASAR_ONLINE_FP8=1
  -e QUASAR_WIDE_LMHEAD=1
  -e QUASAR_WIDE_FP8LIN=1
  -e QUASAR_HC_WIDE=1
  -e QUASAR_HC_BOUNDARY=1
  -e QUASAR_MC_TOPK=1
  -e QUASAR_FUSED_DRAFT_SAMPLE=0
  -e QUASAR_QSA_NVFP4_KV=1
  -e QUASAR_QSA_INPLACE_FP4_DECODE=1
  -e QUASAR_SM120_SPARSE_PREFILL=1
  -e QUASAR_TINY_ROUTER=1
  -e SGLANG_QSA_NVFP4_KV=1
  -e SGLANG_SM120_ONLINE_MXFP8=true
  -e SGLANG_FP8_W8A16_GEMV=1
  -e SGLANG_TRITON_PDL=1
  -e FLASHINFER_GDN_FP16_ACCUM_MMA=1
  -e FLASHINFER_GDN_WY_STRIDED_QKV=1
  -e SGLANG_QSA_META_PAGE_PARALLEL=1
  -e SGLANG_OPT_GDN_FLASHINFER_PREFILL_FUSION=0
  -e SGLANG_OPT_GDN_REPLAYSSM_TILED_COMMIT=1
  -e SGLANG_OPT_GDN_REPLAYSSM_COMMIT_ROWS=1
  -e SGLANG_OPT_GDN_REPLAYSSM_LAZY_FOLD=1
  -e SGLANG_OPT_GDN_VERIFY_CONV_CUDA=1
  -e SGLANG_OPT_SPEC_VERIFY_FUSION=1
  -e SGLANG_OPT_DFLASH_AUX_GRAPH=1
  -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -v "${MODEL_DIR}:/models/nvfp4:ro"
  -v "${CACHE_DIR}:/cache"
  ${EXTRA_MOUNTS[@]+"${EXTRA_MOUNTS[@]}"}
  "${IMAGE}"
  "${QUASAR_ARGS[@]}"
  --
  "${SGLANG_ARGS[@]}"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[quasar-dry-run] '
  printf '%q ' "${DOCKER_CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${DOCKER_CMD[@]}"
