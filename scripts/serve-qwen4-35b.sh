#!/usr/bin/env bash
# Convenience wrapper: launches unified serve-pro6000.sh with --model qwen4-35b.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "${SCRIPT_DIR}/serve-pro6000.sh" --model qwen4-35b "$@"
