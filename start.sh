#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8088}"
HOST="${HOST:-127.0.0.1}"

NORMAL_DIR="${PROJECT_DIR}/models/Swift-Qwen4-35B-A3B-Official-MLX-4bit"
HERETIC_DIR="${PROJECT_DIR}/models/Swift-Qwen4-35B-A3B-Heretic-MLX-Splash-4bit"

PROFILE="${1:-}"

if [ -z "$PROFILE" ]; then
  if [ -d "$NORMAL_DIR" ] && [ -d "$HERETIC_DIR" ]; then
    echo "Select Swift-Qwen4-35B-A3B model to launch:"
    echo "  1) normal   — Swift Official 4-bit (247 tok/s peak, best coding)"
    echo "  2) heretic  — Swift Heretic Abliterated 4-bit (219 tok/s peak, uncensored)"
    printf "Choice [1/2] (default: 1): "
    read -r choice
    case "${choice:-1}" in
      1|normal|swift|official) PROFILE="normal" ;;
      2|heretic|abliterated)   PROFILE="heretic" ;;
      *)
        echo "Invalid choice: ${choice}"
        exit 1
        ;;
    esac
  elif [ -d "$NORMAL_DIR" ]; then
    PROFILE="normal"
  elif [ -d "$HERETIC_DIR" ]; then
    PROFILE="heretic"
  else
    echo "No model found in ${PROJECT_DIR}/models/. Run ./scripts/setup.sh first."
    exit 1
  fi
fi

case "$PROFILE" in
  normal|swift|official|classic|1)
    HF_ID="ukisai/Swift-Qwen4-35B-A3B-MLX-4bit"
    MODEL_DIR="$NORMAL_DIR"
    SERVED_NAME="${MODEL_NAME:-qwen4-35b-swift}"
    LABEL="Swift-Qwen4-35B-A3B Normal (247 tok/s peak, best coding)"
    ;;
  heretic|swift-heretic|abliterated|2)
    HF_ID="CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-MLX-Splash-4bit"
    MODEL_DIR="$HERETIC_DIR"
    SERVED_NAME="${MODEL_NAME:-qwen4-35b-abliterated}"
    LABEL="Swift-Qwen4-35B-A3B Heretic (Abliterated, 219 tok/s peak)"
    ;;
  *)
    echo "Usage: ./start.sh [normal|heretic]"
    exit 1
    ;;
esac

echo ""
echo "Starting Splash 1.8.1 + RadixArk DFlash2..."
echo "  Model:       ${LABEL}"
echo "  OpenAI API:  http://${HOST}:${PORT}/v1"
echo "  Web UI:      http://${HOST}:${PORT}"
echo "  Model ID:    ${SERVED_NAME}"
echo ""

exec splash serve \
  --model "${HF_ID}" \
  --model-dir "${MODEL_DIR}" \
  --draft-model "${PROJECT_DIR}/drafts/Qwen4-35B-A3B-Dflash2" \
  --served-model-name "${SERVED_NAME}" \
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
