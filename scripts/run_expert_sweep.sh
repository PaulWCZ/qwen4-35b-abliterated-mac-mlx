#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

for K in 8 6 12 16; do
  echo "========================================"
  echo "Testing QWEN4_EXPERTS=${K}"
  echo "========================================"
  if [ "$K" = "8" ]; then
    unset QWEN4_EXPERTS || true
    LABEL="k8_stock"
  else
    export QWEN4_EXPERTS="$K"
    LABEL="k${K}_eq4"
  fi

  .venv/bin/omlx serve \
    --base-path "${PROJECT_DIR}/omlx_data" \
    --model-dir "${PROJECT_DIR}/models" \
    --host 127.0.0.1 \
    --port 8088 \
    --hot-cache-max-size 4GB \
    --paged-ssd-cache-dir "${PROJECT_DIR}/omlx_data/ssd_cache" \
    --paged-ssd-cache-max-size 40GB \
    --hot-cache-write-through \
    --initial-cache-blocks 512 \
    --memory-guard-gb 46 \
    --no-hf-cache > "omlx_sweep_${LABEL}.log" 2>&1 &
  SERVER_PID=$!

  # Wait for server to bind
  for _ in $(seq 1 60); do
    if curl -sf http://127.0.0.1:8088/v1/models > /dev/null 2>&1; then
      break
    fi
    sleep 1
  done

  .venv/bin/python scripts/bench_experts.py --label "$LABEL"

  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  sleep 2
done
echo "ALL SWEEP RUNS COMPLETE!"
