# syntax=docker/dockerfile:1
# Quasar v0.40.0 — Standalone SM12x Blackwell LLM Inference Image (PRO 6000/6000D/5000, RTX 5090, GB10/SM121, Multi-GPU TP)
# Built directly from upstream sgl-project/sglang (bc47ea1a) + FlashInfer 0.7.8 + PyTorch 2.15 (CUDA 13.2).

ARG CUDA_VERSION=13.2.1
ARG PYTHON_VERSION=3.12
ARG SGLANG_REF=bc47ea1aa125e400342095b3cf0e6f550b9614f2
ARG FLASHINFER_VERSION=0.7.8
ARG TORCH_VERSION=2.15.0
ARG TILELANG_VERSION=0.1.12
ARG QUASAR_CUDA_ARCHS="12.0a;12.1a"

FROM ghcr.io/astral-sh/uv:latest AS uv

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu24.04 AS base

ARG PYTHON_VERSION
ARG SGLANG_REF
ARG FLASHINFER_VERSION
ARG TORCH_VERSION
ARG TILELANG_VERSION
ARG QUASAR_CUDA_ARCHS

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="12.0+PTX" \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/quasar/.venv \
    XDG_CACHE_HOME=/cache \
    FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    CUDA_CACHE_PATH=/cache/nv_compute \
    CUDA_CACHE_MAXSIZE=2147483648

COPY --from=uv /uv /uvx /usr/local/bin/

RUN --mount=type=cache,target=/var/cache/apt \
    apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates build-essential ninja-build pkg-config \
      libnuma-dev libibverbs-dev libssl-dev && \
    rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install ${PYTHON_VERSION} && \
    uv venv --seed --python ${PYTHON_VERSION} ${VIRTUAL_ENV} && \
    uv pip install --upgrade pip setuptools wheel ninja

ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

WORKDIR /opt/quasar

# 1. Fetch pinned upstream SGLang directly (no third-party downstream fork).
RUN git init /opt/quasar/sglang && \
    git -C /opt/quasar/sglang remote add origin https://github.com/sgl-project/sglang.git && \
    git -C /opt/quasar/sglang fetch --depth 1 origin ${SGLANG_REF} && \
    git -C /opt/quasar/sglang checkout --detach FETCH_HEAD

# 2. Install PyTorch 2.15 (PyPI cu132, compatible with CUDA 13.2+ drivers), FlashInfer 0.7.8
#    + prebuilt SM120 flashinfer-jit-cache, and TileLang.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
      "torch==${TORCH_VERSION}" && \
    uv pip install \
      --extra-index-url https://flashinfer.ai/whl/cu130 \
      "flashinfer-python[cu13]==${FLASHINFER_VERSION}" \
      "flashinfer-jit-cache==${FLASHINFER_VERSION}" \
      "tilelang==${TILELANG_VERSION}"

# 2b. Install upstream SGLang Python package (optional Rust radix ext disabled by default),
#     keeping PyPI cu132 torch & re-pinning FlashInfer + jit-cache so SGLang cannot downgrade them.
ARG SGLANG_BUILD_RUST_EXTS=none
RUN --mount=type=cache,target=/root/.cache/uv \
    SGLANG_BUILD_RUST_EXTS=${SGLANG_BUILD_RUST_EXTS} \
    uv pip install --no-sources \
      -e "/opt/quasar/sglang/python" && \
    uv pip install --no-deps \
      --extra-index-url https://flashinfer.ai/whl/cu130 \
      "flashinfer-python==${FLASHINFER_VERSION}" \
      "flashinfer-jit-cache==${FLASHINFER_VERSION}" && \
    uv pip install "opencv-python-headless"

# 3. AOT-compile Quasar SM12x native CUDA kernels (qf_moe + qf_moe_tc + ZenMoE + QSA/HC/GDN/PDL fatbin: sm_120a + sm_121a)
#    before copying runtime/patches so Python/patch iterations hit Docker layer cache in seconds.
COPY quasar/csrc/ /opt/quasar/quasar/csrc/
RUN QUASAR_CUDA_ARCHS="${QUASAR_CUDA_ARCHS}" MAX_JOBS=4 python /opt/quasar/quasar/csrc/build.py

# 4. Copy Quasar source, apply minimal upstream SGLang & FlashInfer patches, and install Quasar.
COPY pyproject.toml LICENSE NOTICE README.md /opt/quasar/
COPY quasar/ /opt/quasar/quasar/
COPY patches/ /opt/quasar/patches/
COPY scripts/ /opt/quasar/scripts/
COPY tests/ /opt/quasar/tests/

RUN for p in /opt/quasar/patches/sglang/*.patch; do \
      [ -f "$p" ] || continue; \
      echo "[quasar] Applying $p"; \
      git -C /opt/quasar/sglang apply --check "$p"; \
      git -C /opt/quasar/sglang apply "$p"; \
    done && \
    FI_DIR="$(python3 -c 'import flashinfer, os; print(os.path.dirname(flashinfer.__file__))')" && \
    for p in /opt/quasar/patches/flashinfer/*.patch; do \
      [ -f "$p" ] || continue; \
      echo "[quasar] Applying $p"; \
      (cd "$FI_DIR" && git apply --check "$p" && git apply "$p"); \
    done && \
    FI_JC_DIR="$(python3 -c 'import flashinfer_jit_cache, os; print(os.path.dirname(flashinfer_jit_cache.__file__))' 2>/dev/null || true)" && \
    if [ -n "$FI_JC_DIR" ] && [ -d "$FI_JC_DIR/providers/sm120f/jit_cache/cute_sm12x_gemm" ]; then \
      echo "[quasar] Removing shadowed prebuilt cute_sm12x_gemm.so so patched SM120 TMA fences take effect"; \
      rm -rf "$FI_JC_DIR/providers/sm120f/jit_cache/cute_sm12x_gemm"; \
    fi && \
    uv pip install --no-deps -e /opt/quasar && \
    mkdir -p /cache && rm -rf /root/.cache && ln -sfn /cache /root/.cache

# Default Quasar SM12x production feature flags (SM120-only kernels default to auto/capability-gated
# so SM121/DGX Spark, SM100/B200, and SM90/H100 never crash on startup; all individually overridable).
ENV QUASAR_MOE=1 \
    QUASAR_MOE_MAX_T=auto \
    QUASAR_MOE_TC_MIN_T=auto \
    QUASAR_MOE_TC_MAX_T=128 \
    QUASAR_ZEN_PREFILL_MIN_T=129 \
    QUASAR_PREFILL_HC_FP8=1 \
    QUASAR_REASONING_EOS_GUARD=1 \
    QUASAR_ONLINE_FP8=auto \
    QUASAR_DRAFT_LM_HEAD_DTYPE=auto \
    QUASAR_PLE_FILE_REUSE=1 \
    QUASAR_SESSION_PIN_TTL_S=300 \
    QUASAR_WIDE_LMHEAD=1 \
    QUASAR_WIDE_FP8LIN=1 \
    QUASAR_HC_WIDE=1 \
    QUASAR_HC_BOUNDARY=1 \
    QUASAR_MC_TOPK=1 \
    QUASAR_FUSED_DRAFT_SAMPLE=1 \
    QUASAR_NVFP4_KV_FUSED_STORE=1 \
    QUASAR_QSA_NVFP4_KV=1 \
    QUASAR_QSA_INPLACE_FP4_DECODE=1 \
    QUASAR_QSA_PTX_VERIFY=1 \
    QUASAR_SM120_SPARSE_PREFILL=auto \
    QUASAR_SPARSE_MQA_NVFP4=1 \
    QUASAR_SPARSE_MQA_INDEXER_SM120=1 \
    QUASAR_GDP_CHUNK_SM120=1 \
    QUASAR_GDP_PREFILL_CUDA_SM120=1 \
    QUASAR_MXFP8_PIN_TACTIC=1 \
    QUASAR_MXFP8_GEMV=1 \
    QUASAR_MXFP4_MOE_SM120=1 \
    QUASAR_MXFP4_MOE_DECODE_W4A8=0 \
    QUASAR_MXFP4_MOE_PREFILL_SM120=1 \
    QUASAR_MXFP4_MOE_PREFILL_W4A8=1 \
    QUASAR_BLOCK_FP8_MOE_SM120=1 \
    QUASAR_BLOCK_FP8_MOE_MAX_M=1 \
    QUASAR_GDN_VERIFY_SM120=0 \
    QUASAR_GDN_VERIFY_REPLAYSSM_SM120=0 \
    QUASAR_GDP_DECODE_SM120=1 \
    QUASAR_MISTRAL5_GDP_FP8=1 \
    QUASAR_MISTRAL5_ROWWISE_FP8_CUDA=1 \
    QUASAR_MISTRAL5_BF16_GEMV=1 \
    QUASAR_MISTRAL5_LM_HEAD_FP8=1 \
    QUASAR_MISTRAL5_FUSED_SHARED=1 \
    QUASAR_MISTRAL5_FUSED_FC2_NORM=1 \
    QUASAR_MISTRAL5_CUDA_ROUTE=0 \
    QUASAR_MISTRAL5_LMHEAD_M1_CUDA=0 \
    QUASAR_WIDE_RESIDUAL_SM120=1 \
    QUASAR_CLAMPED_RELU2_SM120=1 \
    QUASAR_MISTRAL5_PREWARM=1 \
    QUASAR_TINY_ROUTER=1 \
    QUASAR_SCREENED_LM_HEAD=auto \
    TRITON_DEFAULT_FP_FUSION=1 \
    SGLANG_QSA_NVFP4_KV=1 \
    SGLANG_FP8_W8A16_GEMV=1 \
    SGLANG_SM120_ONLINE_MXFP8=auto \
    SGLANG_TRITON_PDL=1 \
    FLASHINFER_GDN_FP16_ACCUM_MMA=1 \
    FLASHINFER_GDN_WY_STRIDED_QKV=1 \
    SGLANG_QSA_META_PAGE_PARALLEL=1 \
    SGLANG_OPT_GDN_FLASHINFER_PREFILL_FUSION=0 \
    SGLANG_OPT_GDN_REPLAYSSM_TILED_COMMIT=1 \
    SGLANG_OPT_GDN_REPLAYSSM_COMMIT_ROWS=1 \
    SGLANG_OPT_GDN_REPLAYSSM_LAZY_FOLD=1 \
    SGLANG_OPT_GDN_VERIFY_CONV_CUDA=auto \
    SGLANG_OPT_SPEC_VERIFY_FUSION=1 \
    SGLANG_OPT_DFLASH_AUX_GRAPH=1 \
    SGLANG_OPT_FREEZE_ENV_READS=1 \
    SGLANG_HICACHE_JIT_PREWARM=1 \
    SGLANG_FLASHINFER_B12X_MOE_MIN_TOKENS=256 \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LABEL org.opencontainers.image.source="https://github.com/Lesilva/quasar" \
      org.opencontainers.image.description="Quasar Blackwell SM12x LLM Inference Stack (NVFP4 KV, FP4 TC MoE, Adaptive DFlash2, DMTP, HiCache)" \
      org.opencontainers.image.licenses="Apache-2.0"

EXPOSE 30000
ENTRYPOINT ["quasar"]
CMD ["info"]
