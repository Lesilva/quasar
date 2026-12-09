#!/usr/bin/env bash
# Zero-Docker native installer for Quasar (Google Colab G4 RTX PRO 6000, RunPod, Vast.ai, DGX Spark/GB10, bare-metal Ubuntu).
# Creates an isolated Python 3.12 virtualenv under QUASAR_HOME (/opt/quasar/.venv) so Colab's system Python is untouched.
set -euo pipefail

QUASAR_HOME="${QUASAR_HOME:-/opt/quasar}"
QUASAR_REPO_URL="${QUASAR_REPO_URL:-https://github.com/Lesilva/quasar.git}"
QUASAR_REF="${QUASAR_REF:-main}"
QUASAR_RELEASE_TAG="${QUASAR_RELEASE_TAG:-auto}"
SGLANG_REF="${SGLANG_REF:-3f85a4d36a7c8ba06847b25a3ed042e4479e9699}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_VERSION="${TORCH_VERSION:-2.14.1}"
FLASHINFER_VERSION="${FLASHINFER_VERSION:-0.7.6.post1}"
TILELANG_VERSION="${TILELANG_VERSION:-0.1.12}"
QUASAR_BUILD_FROM_SOURCE="${QUASAR_BUILD_FROM_SOURCE:-0}"
CACHE_DIR="${CACHE_DIR:-/tmp/quasar-cache}"
HOST_ARCH="$(uname -m)"

log() { echo "[quasar-install] $*"; }

log "Checking GPU hardware..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader || true
else
  log "WARNING: nvidia-smi not found (continuing CPU/offline install)."
fi

mkdir -p "${QUASAR_HOME}" "${CACHE_DIR}"

# 1. Ensure minimal OS build/runtime libs on Debian/Ubuntu when running as root (e.g. Google Colab).
if [[ "$(id -u)" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
  NEED_PKGS=()
  dpkg -s libnuma-dev >/dev/null 2>&1 || NEED_PKGS+=(libnuma-dev)
  dpkg -s ninja-build >/dev/null 2>&1 || NEED_PKGS+=(ninja-build)
  dpkg -s libssl-dev >/dev/null 2>&1 || NEED_PKGS+=(libssl-dev)
  if [[ ${#NEED_PKGS[@]} -gt 0 ]]; then
    log "Installing system packages: ${NEED_PKGS[*]}"
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${NEED_PKGS[@]}"
  fi
fi

# 2. Ensure `uv` is installed.
if ! command -v uv >/dev/null 2>&1; then
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

# 3. Clone or update Quasar repo.
QUASAR_REPO="${QUASAR_HOME}/repo"
if [[ -d "${QUASAR_REPO}/.git" ]]; then
  log "Updating existing Quasar repo at ${QUASAR_REPO}..."
  git -C "${QUASAR_REPO}" fetch --depth 1 origin "${QUASAR_REF}"
  git -C "${QUASAR_REPO}" checkout -f FETCH_HEAD
else
  log "Cloning Quasar (${QUASAR_REF}) -> ${QUASAR_REPO}..."
  git clone --depth 1 --branch "${QUASAR_REF}" "${QUASAR_REPO_URL}" "${QUASAR_REPO}" 2>/dev/null || {
    git clone "${QUASAR_REPO_URL}" "${QUASAR_REPO}"
    git -C "${QUASAR_REPO}" checkout "${QUASAR_REF}"
  }
fi

# 4. Create isolated Python 3.12 virtualenv via uv.
VENV="${QUASAR_HOME}/.venv"
export UV_PYTHON_INSTALL_DIR="${QUASAR_HOME}/python"
export UV_PYTHON_PREFERENCE="only-managed"
export UV_LINK_MODE="copy"
if [[ ! -x "${VENV}/bin/python" ]]; then
  log "Creating isolated Python ${PYTHON_VERSION} virtualenv at ${VENV}..."
  uv python install "${PYTHON_VERSION}"
  uv venv --seed --python "${PYTHON_VERSION}" "${VENV}"
fi
export VIRTUAL_ENV="${VENV}"
export PATH="${VENV}/bin:${PATH}"

uv pip install -q --upgrade pip setuptools wheel ninja

# 5. Fetch pinned upstream SGLang & apply Quasar's 17 sequential patches.
SGLANG_DIR="${QUASAR_HOME}/sglang"
if [[ -d "${SGLANG_DIR}/.git" ]]; then
  log "Resetting upstream SGLang checkout at ${SGLANG_DIR} -> ${SGLANG_REF}..."
  git -C "${SGLANG_DIR}" reset --hard HEAD >/dev/null
  git -C "${SGLANG_DIR}" clean -fd >/dev/null
  git -C "${SGLANG_DIR}" fetch --depth 1 origin "${SGLANG_REF}"
  git -C "${SGLANG_DIR}" checkout --detach FETCH_HEAD
else
  log "Fetching pinned upstream SGLang @ ${SGLANG_REF}..."
  git init "${SGLANG_DIR}" >/dev/null
  git -C "${SGLANG_DIR}" remote add origin https://github.com/sgl-project/sglang.git
  git -C "${SGLANG_DIR}" fetch --depth 1 origin "${SGLANG_REF}"
  git -C "${SGLANG_DIR}" checkout --detach FETCH_HEAD
fi

log "Applying Quasar patches onto upstream SGLang..."
for p in "${QUASAR_REPO}"/patches/sglang/*.patch; do
  [[ -f "$p" ]] || continue
  echo "  -> $(basename "$p")"
  git -C "${SGLANG_DIR}" apply --check "$p"
  git -C "${SGLANG_DIR}" apply "$p"
done

# 6. Install PyTorch cu130 + FlashInfer 0.7.6.post1 + prebuilt SM120 jit-cache + TileLang + SGLang + Quasar.
log "Installing PyTorch ${TORCH_VERSION}+cu130, FlashInfer ${FLASHINFER_VERSION}, TileLang ${TILELANG_VERSION}..."
uv pip install \
  --index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple \
  "torch==${TORCH_VERSION}" \
  "huggingface_hub[hf_transfer]"

uv pip install \
  --extra-index-url https://flashinfer.ai/whl/cu130 \
  "flashinfer-python[cu13]==${FLASHINFER_VERSION}" \
  "flashinfer-jit-cache==${FLASHINFER_VERSION}" \
  "tilelang==${TILELANG_VERSION}"

log "Installing patched SGLang + Quasar editable packages..."
SGLANG_BUILD_RUST_EXTS=none uv pip install \
  --index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.org/simple \
  -e "${SGLANG_DIR}/python"

# Re-pin FlashInfer + jit-cache + cubin so SGLang's pyproject pin cannot downgrade FlashInfer.
uv pip install --no-deps \
  --extra-index-url https://flashinfer.ai/whl/cu130 \
  "flashinfer-python==${FLASHINFER_VERSION}" \
  "flashinfer-jit-cache==${FLASHINFER_VERSION}"
uv pip install --no-deps \
  --extra-index-url https://flashinfer.ai/whl/cu130 \
  "flashinfer-cubin==${FLASHINFER_VERSION}" 2>/dev/null || true

uv pip install --no-deps -e "${QUASAR_REPO}"

# Verify FlashInfer did not silently downgrade to SGLang's older pyproject pin.
INSTALLED_FI="$(python3 -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))' 2>/dev/null || echo missing)"
if [[ "${INSTALLED_FI}" != "${FLASHINFER_VERSION}" ]]; then
  log "WARNING: flashinfer-python=${INSTALLED_FI} (expected ${FLASHINFER_VERSION}); check pip index."
fi

# Resolve release tag from the checked-out Quasar version when set to auto (prevents stale ABI downloads).
if [[ "${QUASAR_RELEASE_TAG}" == "auto" ]]; then
  QUASAR_RELEASE_TAG="v$(python3 -c 'import quasar; print(quasar.__version__)')"
fi
PREBUILT_SO_CANDIDATES=(
  "qfuse_ext-${QUASAR_RELEASE_TAG}-sm12x-cp312-torch2141-cu130-linux_${HOST_ARCH}.so"
  "qfuse_ext-${QUASAR_RELEASE_TAG}-cp312-cu130-sm120a-sm121a-linux_${HOST_ARCH}.so"
  "qfuse_ext-${QUASAR_RELEASE_TAG}-sm120a-cp312-torch2141-cu130-linux_${HOST_ARCH}.so"
  "qfuse_ext-${QUASAR_RELEASE_TAG}-cp312-cu130-sm120a-linux_${HOST_ARCH}.so"
)
PREBUILT_BASE_URL="https://github.com/Lesilva/quasar/releases/download/${QUASAR_RELEASE_TAG}"

# 7. Provision SM12x AOT qfuse_ext.so (instant prebuilt sm120a+sm121a fatbin download w/ SHA256 check, or source build fallback).
BUILD_DIR="${QUASAR_REPO}/quasar/build"
mkdir -p "${BUILD_DIR}"
SO_DST="${BUILD_DIR}/qfuse_ext.so"

install_prebuilt_so() {
  local cand
  for cand in "${PREBUILT_SO_CANDIDATES[@]}"; do
    local tmp_so="${BUILD_DIR}/${cand}"
    local tmp_sha="${tmp_so}.sha256"
    log "Trying prebuilt SM12x kernel ${cand}..."
    if curl -fsSL "${PREBUILT_BASE_URL}/${cand}" -o "${tmp_so}" \
       && curl -fsSL "${PREBUILT_BASE_URL}/${cand}.sha256" -o "${tmp_sha}"; then
      if (cd "${BUILD_DIR}" && sha256sum -c "$(basename "${tmp_sha}")"); then
        mv -f "${tmp_so}" "${SO_DST}"
        rm -f "${tmp_sha}"
        log "Verified prebuilt SM12x qfuse_ext.so -> ${SO_DST}"
        return 0
      fi
      log "WARNING: SHA256 mismatch on ${cand}; discarding."
    fi
    rm -f "${tmp_so}" "${tmp_sha}"
  done
  return 1
}

if [[ "${QUASAR_BUILD_FROM_SOURCE}" != "1" ]] && install_prebuilt_so; then
  true
elif command -v nvcc >/dev/null 2>&1; then
  BUILD_ARCHS="${QUASAR_CUDA_ARCHS:-12.0a}"
  if [[ "${HOST_ARCH}" == "aarch64" ]]; then
    BUILD_ARCHS="${QUASAR_CUDA_ARCHS:-12.1a}"
  fi
  log "Building SM12x qfuse_ext.so from source (QUASAR_CUDA_ARCHS=${BUILD_ARCHS})..."
  QUASAR_CUDA_ARCHS="${BUILD_ARCHS}" MAX_JOBS=4 quasar build-kernels || log "WARNING: Source build failed (nvcc may be < 12.8); Quasar will safely fall back to FlashInfer CUTLASS."
else
  log "NOTE: Prebuilt binary unavailable for ${HOST_ARCH} and nvcc not found; Quasar will safely run with FlashInfer CUTLASS fallback."
fi

# 8. Expose `quasar` CLI globally if /usr/local/bin is writable.
if [[ -w /usr/local/bin ]]; then
  ln -sf "${VENV}/bin/quasar" /usr/local/bin/quasar
fi

export XDG_CACHE_HOME="${CACHE_DIR}"
export FLASHINFER_WORKSPACE_BASE="${CACHE_DIR}/flashinfer"
export TILELANG_CACHE_DIR="${CACHE_DIR}/tilelang"

log "Installation complete! Running quasar doctor..."
quasar doctor
