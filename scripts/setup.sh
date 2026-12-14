#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

TARGET="${1:-both}"

echo "==> [1/4] Installing Splash (C++/Metal 4 engine, requires macOS 26.4+)..."
brew tap incoai/tap
brew install incoai/tap/splash

echo "==> [2/4] Setting up uv environment (for hf-xet fast downloads & benchmarks)..."
uv sync --python 3.13

echo "==> [3/4] Downloading RadixArk DFlash2 draft model (0.74 GB)..."
.venv/bin/hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "${PROJECT_DIR}/drafts/Qwen4-35B-A3B-Dflash2"

echo "==> [4/4] Downloading Swift-Qwen4-35B-A3B model(s): ${TARGET}"

if [ "$TARGET" = "normal" ] || [ "$TARGET" = "both" ]; then
  NORMAL_DIR="${PROJECT_DIR}/models/Swift-Qwen4-35B-A3B-Official-MLX-4bit"
  .venv/bin/hf download ukisai/Swift-Qwen4-35B-A3B-MLX-4bit --local-dir "$NORMAL_DIR"
  echo "==> Converting F16 scales -> BF16 & transposing conv1d.weight for Splash compatibility..."
  .venv/bin/python -c "
import glob, os
import mlx.core as mx
for p in sorted(glob.glob('${NORMAL_DIR}/*.safetensors')):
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
print('Splash BF16/conv1d conversion complete!')
"
fi

if [ "$TARGET" = "heretic" ] || [ "$TARGET" = "both" ]; then
  .venv/bin/hf download CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-MLX-Splash-4bit \
    --local-dir "${PROJECT_DIR}/models/Swift-Qwen4-35B-A3B-Heretic-MLX-Splash-4bit"
fi

echo ""
echo "Setup complete! Launch with:"
echo "  ./start.sh          # Interactive selector (normal or heretic)"
echo "  ./start.sh normal   # Swift Official (247 tok/s peak)"
echo "  ./start.sh heretic  # Swift Heretic Abliterated (219 tok/s peak)"
