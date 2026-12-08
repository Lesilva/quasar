#!/usr/bin/env bash
# Build standalone Quasar SM120 Docker image (zero Pennyroyal dependency).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="$(python3 -c "import re; print(re.search(r'__version__\s*=\s*\"([^\"]+)\"', open('${REPO_ROOT}/quasar/__init__.py').read()).group(1))" 2>/dev/null || echo "latest")"
TAG="${1:-${TAG:-${QUASAR_IMAGE_TAG:-quasar:${VERSION}-sm120}}}"
SGLANG_REF="${SGLANG_REF:-3f85a4d36a7c8ba06847b25a3ed042e4479e9699}"
FLASHINFER_VERSION="${FLASHINFER_VERSION:-0.7.6.post1}"
QUASAR_CUDA_ARCHS="${QUASAR_CUDA_ARCHS:-12.0a;12.1a}"

DOCKER_BUILDKIT=1 docker build \
  -f "${REPO_ROOT}/docker/Dockerfile" \
  --build-arg "SGLANG_REF=${SGLANG_REF}" \
  --build-arg "FLASHINFER_VERSION=${FLASHINFER_VERSION}" \
  --build-arg "QUASAR_CUDA_ARCHS=${QUASAR_CUDA_ARCHS}" \
  -t "${TAG}" \
  "${REPO_ROOT}"

echo "[quasar] Built ${TAG}"
