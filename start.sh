#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config/models.sh
source "${PROJECT_DIR}/config/models.sh"

PROFILE="${1:-}"

if [ -z "$PROFILE" ]; then
  if [ -d "$NORMAL_DIR" ] && [ -d "$HERETIC_DIR" ]; then
    echo "Select Swift-Qwen4-35B-A3B model to launch:"
    echo "  1) normal   — ${NORMAL_LABEL}"
    echo "  2) heretic  — ${HERETIC_LABEL}"
    printf "Choice [1/2] (default: 1): "
    read -r choice
    case "${choice:-1}" in
      1|normal|swift|official) PROFILE="normal" ;;
      2|heretic|abliterated)   PROFILE="heretic" ;;
      *)
        echo "Invalid choice: ${choice}" >&2
        exit 1
        ;;
    esac
  elif [ -d "$NORMAL_DIR" ]; then
    PROFILE="normal"
  elif [ -d "$HERETIC_DIR" ]; then
    PROFILE="heretic"
  else
    echo "No model found in ${PROJECT_DIR}/models/. Run ./scripts/setup.sh first." >&2
    exit 1
  fi
fi

case "$PROFILE" in
  normal|swift|official|classic|1)
    HF_ID="$NORMAL_HF_ID"
    MODEL_DIR="$NORMAL_DIR"
    SERVED_NAME="${MODEL_NAME:-$NORMAL_SERVED_NAME}"
    LABEL="$NORMAL_LABEL"
    ;;
  heretic|swift-heretic|abliterated|2)
    HF_ID="$HERETIC_HF_ID"
    MODEL_DIR="$HERETIC_DIR"
    SERVED_NAME="${MODEL_NAME:-$HERETIC_SERVED_NAME}"
    LABEL="$HERETIC_LABEL"
    ;;
  *)
    echo "Usage: ./start.sh [normal|heretic]" >&2
    exit 1
    ;;
esac

echo ""
echo "Starting Splash + RadixArk DFlash2..."
echo "  Model:       ${LABEL}"
echo "  OpenAI API:  http://${SPLASH_HOST}:${SPLASH_PORT}/v1"
echo "  Web UI:      http://${SPLASH_HOST}:${SPLASH_PORT}"
echo "  Status:      http://${SPLASH_HOST}:${SPLASH_PORT}/status"
echo "  Model ID:    ${SERVED_NAME}"
echo ""

exec splash serve \
  --model "${HF_ID}" \
  --model-dir "${MODEL_DIR}" \
  --draft-model "${DRAFT_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --announce-served-name \
  --host "${SPLASH_HOST}" \
  --port "${SPLASH_PORT}" \
  --kv-format "${SPLASH_KV_FORMAT}" \
  --activations "${SPLASH_ACTIVATIONS}" \
  --max-memory "${SPLASH_MAX_MEMORY}" \
  --max-context "${SPLASH_MAX_CONTEXT}" \
  --persistent-cache \
  --cache-dir "${SPLASH_CACHE_DIR}" \
  --offline
