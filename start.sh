#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8088}"
HOST="${HOST:-127.0.0.1}"

echo "Starting Splash 1.8.1 + RadixArk DFlash2 for Qwen4-35B-A3B Abliterated..."
echo "  OpenAI API:  http://${HOST}:${PORT}/v1"
echo "  Web UI:      http://${HOST}:${PORT}"
echo "  Model alias: qwen4-35b-abliterated"
echo "  Stack:       C++/Metal 4 · DFlash2 · INT8 KV · BF16 Activations · 128K Ctx"
echo ""

exec splash serve \
  --model Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP \
  --model-dir "${PROJECT_DIR}/models/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP" \
  --draft-model "${PROJECT_DIR}/drafts/Qwen4-35B-A3B-Dflash2" \
  --served-model-name qwen4-35b-abliterated \
  --announce-served-name \
  --host "${HOST}" \
  --port "${PORT}" \
  --kv-format int8 \
  --activations bf16 \
  --max-memory 46G \
  --max-context 128K \
  --persistent-cache \
  --cache-dir "${PROJECT_DIR}/splash_cache" \
  --offline
