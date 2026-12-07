#!/usr/bin/env bash
# Build standalone Quasar SM120 Docker image (zero Pennyroyal dependency).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${TAG:-quasar:0.19.3-sm120}"
SGLANG_REF="${SGLANG_REF:-3f85a4d36a7c8ba06847b25a3ed042e4479e9699}"
FLASHINFER_VERSION="${FLASHINFER_VERSION:-0.7.6.post1}"

DOCKER_BUILDKIT=1 docker build \
  -f "${REPO_ROOT}/docker/Dockerfile" \
  --build-arg "SGLANG_REF=${SGLANG_REF}" \
  --build-arg "FLASHINFER_VERSION=${FLASHINFER_VERSION}" \
  -t "${TAG}" \
  "${REPO_ROOT}"

echo "[quasar] Built ${TAG}"
