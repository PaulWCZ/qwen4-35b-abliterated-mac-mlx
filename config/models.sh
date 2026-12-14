#!/usr/bin/env bash
# Single source of truth for model repositories, local paths, and Splash defaults.
# Sourced by start.sh and scripts/setup.sh.

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Draft model (shared across all Qwen4-35B-A3B variants)
DRAFT_HF_ID="RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_DIR="${PROJECT_DIR}/drafts/Qwen4-35B-A3B-Dflash2"

# Model profiles
NORMAL_HF_ID="ukisai/Swift-Qwen4-35B-A3B-MLX-4bit"
NORMAL_DIR="${PROJECT_DIR}/models/Swift-Qwen4-35B-A3B-Official-MLX-4bit"
NORMAL_SERVED_NAME="qwen4-35b-swift"
NORMAL_LABEL="Swift-Qwen4-35B-A3B Normal (247 tok/s peak, best coding)"

HERETIC_HF_ID="CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-MLX-Splash-4bit"
HERETIC_DIR="${PROJECT_DIR}/models/Swift-Qwen4-35B-A3B-Heretic-MLX-Splash-4bit"
HERETIC_SERVED_NAME="qwen4-35b-abliterated"
HERETIC_LABEL="Swift-Qwen4-35B-A3B Heretic (Abliterated, 219 tok/s peak)"

# Default Splash runtime settings (tuned for Apple M4 Pro 64GB)
SPLASH_HOST="${HOST:-127.0.0.1}"
SPLASH_PORT="${PORT:-8088}"
SPLASH_KV_FORMAT="${KV_FORMAT:-int8}"
SPLASH_ACTIVATIONS="${ACTIVATIONS:-bf16}"
SPLASH_MAX_MEMORY="${MAX_MEMORY:-46G}"
SPLASH_MAX_CONTEXT="${MAX_CONTEXT:-128K}"
SPLASH_CACHE_DIR="${PROJECT_DIR}/splash_cache"
