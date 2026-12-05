#!/usr/bin/env bash
# Unified Quasar v0.13.0 deployment script for 1x RTX PRO 6000 Blackwell 96 GB (SM120, 350 W).
# Supports switching between Qwen3.8 Flash-Next (524K YaRN, 1.5M+ KV) and Qwen4-35B-A3B (Native 1M/8M) via --model / --profile,
# plus NEXTN MTP or DFlash2 block-diffusion speculative decoding via --spec-algo, and optional Host-RAM NVFP4 HiCache via --hicache-size.
set -euo pipefail

IMAGE="${IMAGE:-quasar:0.13.0-sm120}"
PROFILE="${PROFILE:-auto}"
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
PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-2048}"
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
  --model-dir DIR      Local model checkpoint directory (or MODEL_DIR env var)
  --cache-dir DIR      Persistent FlashInfer/TileLang cache dir (default: /var/cache/quasar)
  --image IMG          Docker image tag (default: quasar:0.13.0-sm120)
  --name NAME          Container name (default: quasar-qwen38 / quasar-qwen4-35b / quasar-pro6000)
  --port PORT          HTTP port (default: 30000)
  --served-model-name  Exposed OpenAI/Anthropic model ID (auto-defaulted per profile)
  --mem-fraction VAL   Override --mem-fraction-static (default: 0.962 for qwen38, 0.930 for qwen4-35b)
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
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen38-exl3-ple8}"
    MEM_FRACTION="${MEM_FRACTION:-0.962}"
    ;;
  qwen4|qwen4-35b|qwen4-35b-1m)
    RESOLVED_PROFILE="qwen4-35b-1m"
    NAME="${NAME:-quasar-qwen4-35b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
    MEM_FRACTION="${MEM_FRACTION:-0.930}"
    ;;
  qwen4-8m|qwen4-35b-8m)
    RESOLVED_PROFILE="qwen4-35b-8m"
    NAME="${NAME:-quasar-qwen4-35b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
    MEM_FRACTION="${MEM_FRACTION:-0.950}"
    ;;
  auto)
    RESOLVED_PROFILE="auto"
    NAME="${NAME:-quasar-pro6000}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-quasar-model}"
    ;;
  *)
    echo "Unsupported --model/--profile: ${PROFILE} (expected auto | qwen38 | qwen4-35b)" >&2
    exit 2
    ;;
esac

: "${MODEL_DIR:?Set --model-dir DIR (or MODEL_DIR env var) to the local model checkpoint directory}"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  mkdir -p "${CACHE_DIR}"
fi

EXTRA_MOUNTS=()
QUASAR_ARGS=(
  serve
  --profile "${RESOLVED_PROFILE}"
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
  --gpus device=0 --network host --ipc host --ulimit memlock=-1:-1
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
