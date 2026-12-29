#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-perkzzzz/MidRobo}"
SERVED_NAME="${SERVED_NAME:-midrobo}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"

# Note on closed-loop benchmark reproduction:
# 1. --generation-config vllm + --override-generation-config enforces deterministic greedy decoding
#    (T=0.0, top_p=1.0, max_new_tokens=8192) even when an evaluation harness omits `temperature`
#    in its /v1/chat/completions payload (avoiding HF generation_config.json's T=1.0 sampling default).
# 2. --default-chat-template-kwargs '{"enable_thinking":false}' sets [Thinking: OFF] as the server
#    default while still allowing per-request overrides via chat_template_kwargs.enable_thinking
#    (used by Dynamic-Hybrid and Always-ON modes).
# 3. --limit-mm-per-prompt '{"image":100,"video":0}' supports multi-camera 20-image sliding windows.
exec vllm serve "${MODEL_ID}" \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --tensor-parallel-size "${TP_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --limit-mm-per-prompt '{"image":100,"video":0}' \
  --skip-mm-profiling \
  --generation-config vllm \
  --override-generation-config '{"temperature":0.0,"top_p":1.0,"max_new_tokens":8192}' \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --mamba-cache-mode align \
  --seed 1
