#!/usr/bin/env bash
# Build standalone Quasar SM120 Docker image (zero Pennyroyal dependency).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${TAG:-quasar:0.2.0-sm120}"
SGLANG_REF="${SGLANG_REF:-79bc8ce8d4df09234c9c0d7cb63bb9f459205c2b}"
FLASHINFER_VERSION="${FLASHINFER_VERSION:-0.7.5.post1}"

DOCKER_BUILDKIT=1 docker build \
  -f "${REPO_ROOT}/docker/Dockerfile" \
  --build-arg "SGLANG_REF=${SGLANG_REF}" \
  --build-arg "FLASHINFER_VERSION=${FLASHINFER_VERSION}" \
  -t "${TAG}" \
  "${REPO_ROOT}"

echo "[quasar] Built ${TAG}"
