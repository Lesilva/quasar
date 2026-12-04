#!/usr/bin/env bash
# Check whether all Quasar upstream SGLang patches apply cleanly to a target upstream ref.
# Usage: ./scripts/rebase-sglang.sh [target_ref]   (default: main)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_REF="${1:-main}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[quasar] Shallow-fetching sgl-project/sglang @ ${TARGET_REF} ..."
git init -q "${TMP_DIR}/sglang"
git -C "${TMP_DIR}/sglang" remote add origin https://github.com/sgl-project/sglang.git
git -C "${TMP_DIR}/sglang" fetch --depth 1 origin "${TARGET_REF}"
git -C "${TMP_DIR}/sglang" checkout -q --detach FETCH_HEAD
RESOLVED="$(git -C "${TMP_DIR}/sglang" rev-parse HEAD)"
echo "[quasar] Resolved upstream commit: ${RESOLVED}"

FAILED=0
for p in "${REPO_ROOT}"/patches/sglang/*.patch; do
  [ -f "$p" ] || continue
  name="$(basename "$p")"
  if git -C "${TMP_DIR}/sglang" apply --check "$p" 2>/dev/null; then
    git -C "${TMP_DIR}/sglang" apply "$p"
    echo "  [PASS] ${name}"
  else
    echo "  [CONFLICT] ${name}"
    git -C "${TMP_DIR}/sglang" apply --check "$p" || true
    FAILED=1
  fi
done

if [[ "${FAILED}" -ne 0 ]]; then
  echo "[quasar] One or more patches need rebase against ${RESOLVED}."
  exit 1
fi

echo "[quasar] All patches apply cleanly to sgl-project/sglang @ ${RESOLVED}!"
echo "[quasar] To bump baseline, update UPSTREAM_SGLANG_REF in quasar/__init__.py and SGLANG_REF in docker/Dockerfile."
