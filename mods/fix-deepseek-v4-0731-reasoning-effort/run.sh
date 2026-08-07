#!/bin/bash
set -euo pipefail

PREFIX="[fix-deepseek-v4-0731-reasoning-effort]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
VLLM_ROOT="$PYTHON_ROOT/vllm"
TARGET_DIR="$VLLM_ROOT/tokenizers"
PATCHER="$MOD_DIR/patch_reasoning_effort.py"

echo "=== DeepSeek-V4-Flash-0731 reasoning-effort encoding mod ==="

if [[ ! -d "$VLLM_ROOT" ]]; then
    echo "$PREFIX vLLM package not found at $VLLM_ROOT" >&2
    exit 1
fi

if [[ ! -f "$PATCHER" ]]; then
    echo "$PREFIX patcher not found at $PATCHER" >&2
    exit 1
fi

if [[ ! -d "$TARGET_DIR" ]]; then
    echo "$PREFIX vLLM tokenizers package not found at $TARGET_DIR" >&2
    exit 1
fi

python3 "$PATCHER" --check "$TARGET_DIR"
python3 "$PATCHER" "$TARGET_DIR"
python3 "$PATCHER" --check "$TARGET_DIR"

find "$TARGET_DIR" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

echo "$PREFIX low / high / max now render the official 0731 prompt forms."
echo "$PREFIX invalid effort strings are rejected, never escalated to high."
echo "=== OK: reasoning effort matches the checkpoint's encoding/encoding_dsv4.py ==="
