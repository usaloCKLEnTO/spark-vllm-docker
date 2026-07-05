#!/bin/bash
set -e

# Apply mods
echo "=== Applying mods ==="
export WORKSPACE_DIR=/workspace/vllm

cd /workspace/mods/fix-qwen3-coder-next && bash run.sh
cd /workspace/mods/fix-qwen3.5-chat-template && bash run.sh

# NOTE: No MoE tuning configs for GB10 yet.
# B200 configs CRASH at gpu_mem 0.85 and are NEUTRAL at 0.7.
# Proper GB10 tuning requires running the Triton autotuner on this hardware.

# Launch vLLM — proven best config
echo "=== Starting vLLM serve ==="
cd $WORKSPACE_DIR

exec vllm serve Qwen/Qwen3.5-35B-A3B-FP8 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 131072 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.7 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --kv-cache-dtype fp8 \
  --load-format fastsafetensors \
  --attention-backend flashinfer \
  --enable-prefix-caching \
  --chat-template unsloth.jinja \
  -tp 1
