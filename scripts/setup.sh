#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
# shellcheck source=../config/models.sh
source "${PROJECT_DIR}/config/models.sh"

TARGET="${1:-both}"

convert_for_splash() {
  local model_dir="$1"
  echo "==> Preparing Splash-compatible BF16 scales & conv1d layout in ${model_dir}..."
  .venv/bin/python -c "
import glob, os
import mlx.core as mx
for p in sorted(glob.glob('${model_dir}/*.safetensors')):
    w = mx.load(p)
    changed = False
    for k, v in list(w.items()):
        if v.dtype == mx.float16:
            v = v.astype(mx.bfloat16)
            changed = True
        if 'conv1d.weight' in k and v.ndim == 3 and v.shape[-1] != 1:
            v = mx.moveaxis(v, 2, 1)
            changed = True
        w[k] = v
    if changed:
        tmp = p + '.tmp.safetensors'
        mx.save_safetensors(tmp, w)
        os.replace(tmp, p)
print('Splash weight preparation complete.')
"
}

echo "==> [1/4] Installing Splash (C++/Metal 4 engine, requires macOS 26.4+)..."
brew tap incoai/tap
brew install incoai/tap/splash

echo "==> [2/4] Syncing Python 3.13 environment with uv..."
uv sync --python 3.13

echo "==> [3/4] Downloading RadixArk DFlash2 draft model (0.74 GB)..."
.venv/bin/hf download "${DRAFT_HF_ID}" --local-dir "${DRAFT_DIR}"

echo "==> [4/4] Downloading Swift-Qwen4-35B-A3B profile(s): ${TARGET}"
case "$TARGET" in
  normal)
    .venv/bin/hf download "${NORMAL_HF_ID}" --local-dir "${NORMAL_DIR}"
    convert_for_splash "${NORMAL_DIR}"
    ;;
  heretic)
    .venv/bin/hf download "${HERETIC_HF_ID}" --local-dir "${HERETIC_DIR}"
    ;;
  both)
    .venv/bin/hf download "${NORMAL_HF_ID}" --local-dir "${NORMAL_DIR}"
    convert_for_splash "${NORMAL_DIR}"
    .venv/bin/hf download "${HERETIC_HF_ID}" --local-dir "${HERETIC_DIR}"
    ;;
  *)
    echo "Usage: ./scripts/setup.sh [both|normal|heretic]" >&2
    exit 1
    ;;
esac

echo ""
echo "Setup complete! Launch your local API server with:"
echo "  ./start.sh"
