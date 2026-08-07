#!/bin/bash
set -euo pipefail

PREFIX="[dspark-draft-quant-evidence]"
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON_ROOT="/usr/local/lib/python3.12/dist-packages"
PYTHON_ROOT="${VLLM_SITE_PACKAGES:-${PYTHON_ROOT:-$DEFAULT_PYTHON_ROOT}}"
VLLM_ROOT="$PYTHON_ROOT/vllm"
TARGET_DIR="$VLLM_ROOT/models/deepseek_v4"
PATCHER="$MOD_DIR/patch_draft_quant_evidence.py"

echo "=== DSpark draft quantization evidence mod ==="

if [[ ! -d "$VLLM_ROOT" ]]; then
    echo "$PREFIX vLLM package not found at $VLLM_ROOT" >&2
    exit 1
fi

if [[ ! -f "$PATCHER" ]]; then
    echo "$PREFIX patcher not found at $PATCHER" >&2
    exit 1
fi

if [[ ! -d "$TARGET_DIR" ]]; then
    echo "$PREFIX deepseek_v4 model package not found at $TARGET_DIR" >&2
    exit 1
fi

python3 "$PATCHER" --check "$TARGET_DIR"
python3 "$PATCHER" "$TARGET_DIR"
python3 "$PATCHER" --check "$TARGET_DIR"

# The patcher compiles its own result before writing; verify the file on
# disk imports-compiles too, so a launch never proceeds over a runtime this
# mod has left unparseable.
python3 -m py_compile "$TARGET_DIR/nvidia/dspark.py"
echo "$PREFIX instrumented dspark.py compiles."

find "$TARGET_DIR" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

echo "$PREFIX the draft now reports its own resolved quantization per mtp stage."
echo "=== OK: DSpark draft quantization is stated, not inferred ==="
