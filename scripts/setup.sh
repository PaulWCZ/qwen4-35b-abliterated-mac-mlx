#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

MODEL_REPO="Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP"
DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"

echo "==> [1/3] Installing Splash (C++/Metal 4 engine, requires macOS 26.4+)..."
brew tap incoai/tap
brew install incoai/tap/splash

echo "==> [2/3] Setting up uv environment (for hf-xet fast downloads & benchmarks)..."
uv sync --python 3.13

echo "==> [3/3] Downloading Qwen4-35B-A3B Abliterated (~33 GB) + RadixArk DFlash2 (0.74 GB)..."
.venv/bin/hf download "$MODEL_REPO" --local-dir "${PROJECT_DIR}/models/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP"
.venv/bin/hf download "$DRAFT_REPO" --local-dir "${PROJECT_DIR}/drafts/Qwen4-35B-A3B-Dflash2"

echo ""
echo "Setup complete! Start your 200+ tok/s local API server with:"
echo "  ./start.sh"
