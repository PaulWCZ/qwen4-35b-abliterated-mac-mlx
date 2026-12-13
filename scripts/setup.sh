#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

OMLX_WHEEL_URL="https://github.com/jundot/omlx/releases/download/v0.8.6rc1/omlx-0.8.6rc1-cp313-cp313-macosx_15_0_universal2.whl"
MODEL_REPO="Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP"
MODEL_DIR="${PROJECT_DIR}/models/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP"

echo "==> [1/4] Creating Python 3.13 virtual environment with uv..."
uv sync --python 3.13

echo "==> [2/4] Installing prebuilt oMLX wheel (includes custom Metal kernels)..."
uv pip install "$OMLX_WHEEL_URL"

echo "==> [3/4] Applying EMNLP 2026 Eq. 4 MoE router hook (QWEN4_EXPERTS)..."
.venv/bin/python scripts/apply_eq4_patch.py

echo "==> [4/4] Downloading ${MODEL_REPO} (~33 GB)..."
.venv/bin/hf download "$MODEL_REPO" --local-dir "$MODEL_DIR"

echo ""
echo "Setup complete! Start your local API server with:"
echo "  ./start_server.sh"
