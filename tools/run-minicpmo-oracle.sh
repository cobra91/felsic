#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

set -euo pipefail

SERVER_BIN="${SERVER_BIN:-$HOME/dev/llama.cpp-omni/build/bin/llama-omni-server}"
MODEL_PATH="${MODEL_PATH:-$HOME/FelsicModels/minicpm-o-5.5/MiniCPM-o-5_5-mix_q3gud_im.gguf}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/FelsicModels/minicpm-o-5.5/output}"
PORT="${PORT:-19095}"
CONTEXT_SIZE="${CONTEXT_SIZE:-8192}"

if [[ ! -x "$SERVER_BIN" ]]; then
  echo "Error: llama-omni-server not found or not executable at $SERVER_BIN" >&2
  exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Error: model not found at $MODEL_PATH" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Current GPU VRAM status:"
  nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader,nounits | sed 's/^/  /'
fi

mkdir -p "$OUTPUT_DIR"

# Verified LES 2.0 + full-duplex voice tuning (OpenSQZ/MiniCPM-V-CookBook)
export OMNI_TTS_RETRY_FIRST=1
export LLAMA_MOE_KEEP_DECODE=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8
export LLAMA_MOE_IO_THREADS=8
export LLAMA_MOE_F_NOCACHE=0
export OMNI_O5_EAGER_PCM=1
export OMNI_O5_AUDIO_GRACE_MS=120
export OMNI_O5_REQUIRE_PROMPT_CACHE=1

echo ""
echo "Starting llama-omni-server on http://127.0.0.1:${PORT} ..."
echo "Once healthy, initialize omni context with:"
echo "  curl -X POST http://127.0.0.1:${PORT}/v1/stream/omni_init -H 'Content-Type: application/json' -d '{\"media_type\":2,\"duplex_mode\":true,\"use_tts\":true,\"fc_mode\":false,\"output_dir\":\"${OUTPUT_DIR}\"}'"

ROOT_DIR="$(cd "$(dirname "$SERVER_BIN")/../.." && pwd)"
cd "$ROOT_DIR"
exec "$SERVER_BIN" \
  -m "$MODEL_PATH" \
  -ngl 99 \
  -c "$CONTEXT_SIZE" \
  -b 2048 \
  -ub 512 \
  -t 8 \
  --seed 123 \
  --host 127.0.0.1 \
  --port "$PORT"
