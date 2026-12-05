#!/usr/bin/env bash
# Unified Quasar deployment wrapper (all supported NVIDIA GPUs: PRO 6000 / 6000D / 5000 / RTX 5090 / TP=1..8).
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/serve-pro6000.sh" "$@"
