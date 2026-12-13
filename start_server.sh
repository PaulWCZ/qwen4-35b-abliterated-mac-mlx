#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8088}"
HOST="${HOST:-127.0.0.1}"
export QWEN4_EXPERTS="${QWEN4_EXPERTS:-16}"

echo "Starting optimized oMLX server for Qwen4-35B-A3B Abliterated..."
echo "  OpenAI API:    http://${HOST}:${PORT}/v1"
echo "  Anthropic API: http://${HOST}:${PORT}/v1/messages"
echo "  Web UI:        http://${HOST}:${PORT}"
echo "  Model alias:   qwen4-35b-abliterated"
echo "  MoE Experts:   k=${QWEN4_EXPERTS} (Eq. 4 per-token norm rescale)"
echo ""

exec "${PROJECT_DIR}/.venv/bin/omlx" serve \
  --base-path "${PROJECT_DIR}/omlx_data" \
  --model-dir "${PROJECT_DIR}/models" \
  --host "${HOST}" \
  --port "${PORT}" \
  --hot-cache-max-size 4GB \
  --paged-ssd-cache-dir "${PROJECT_DIR}/omlx_data/ssd_cache" \
  --paged-ssd-cache-max-size 40GB \
  --hot-cache-write-through \
  --initial-cache-blocks 512 \
  --memory-guard-gb 46 \
  --no-hf-cache
