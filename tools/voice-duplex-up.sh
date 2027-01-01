#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${FELSIC_VOICE_VENV:-${HOME}/.local/share/felsic-voice-venv}"
MODELS="${FELSIC_VOICE_MODELS:-${HOME}/.local/share/felsic-voice-models}"
VOICE_NAME="${FELSIC_PIPER_VOICE:-fr_FR-siwis-medium}"
PORT="${FELSIC_DUPLEX_PORT:-8080}"
FAST_URL="${FELSIC_FAST_URL:-http://127.0.0.1:8081}"
FAST_MODEL="${FELSIC_FAST_MODEL:-Qwen3.5-4B-Q4_0.gguf}"
HEAVY_URL="${FELSIC_HEAVY_URL:-}"
HEAVY_MODEL="${FELSIC_HEAVY_MODEL:-}"
LANG_CODE="${FELSIC_VOICE_LANG:-fr}"
ALLOWED_PORTS="${FELSIC_ALLOWED_ORIGIN_PORTS:-8090}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="${2:?--port requires a value}"; shift 2 ;;
    --fast-url) FAST_URL="${2:?--fast-url requires a value}"; shift 2 ;;
    --fast-model) FAST_MODEL="${2:?--fast-model requires a value}"; shift 2 ;;
    --heavy-url) HEAVY_URL="${2:?--heavy-url requires a value}"; shift 2 ;;
    --heavy-model) HEAVY_MODEL="${2:?--heavy-model requires a value}"; shift 2 ;;
    --lang) LANG_CODE="${2:?--lang requires a value}"; shift 2 ;;
    --voice-name) VOICE_NAME="${2:?--voice-name requires a value}"; shift 2 ;;
    --allowed-origin-ports) ALLOWED_PORTS="${2:?--allowed-origin-ports requires a value}"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${MODELS}"
if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "[Felsic Voice] Creating isolated voice venv at ${VENV}..."
  python3 -m venv "${VENV}"
fi
if ! "${VENV}/bin/python" -c "import websockets, faster_whisper, piper, numpy" >/dev/null 2>&1; then
  echo "[Felsic Voice] Installing voice duplex dependencies in ${VENV}..."
  "${VENV}/bin/python" -m pip install -q --upgrade pip
  "${VENV}/bin/python" -m pip install -q websockets faster-whisper piper-tts numpy
fi

find_voice_onnx() {
  find "${MODELS}" -type f -name "${VOICE_NAME}.onnx" 2>/dev/null | awk 'NR==1{print}' || true
}

ONNX_PATH="$(find_voice_onnx)"
if [[ -z "${ONNX_PATH}" ]]; then
  echo "[Felsic Voice] Downloading Piper neural voice ${VOICE_NAME}..."
  HELP_OUT="$("${VENV}/bin/python" -m piper.download_voices --help 2>&1 || true)"
  if [[ "${HELP_OUT}" == *"--data-dir"* ]]; then
    "${VENV}/bin/python" -m piper.download_voices --data-dir "${MODELS}" "${VOICE_NAME}"
  else
    "${VENV}/bin/python" -m piper.download_voices --download-dir "${MODELS}" "${VOICE_NAME}"
  fi
  ONNX_PATH="$(find_voice_onnx)"
  if [[ -z "${ONNX_PATH}" ]]; then
    echo "[Felsic Voice] Error: ${VOICE_NAME}.onnx not found in ${MODELS} after download." >&2
    exit 1
  fi
fi

exec "${VENV}/bin/python" "${SCRIPT_DIR}/local_duplex_bridge.py" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --fast-url "${FAST_URL}" \
  --fast-model "${FAST_MODEL}" \
  --heavy-url "${HEAVY_URL}" \
  --heavy-model "${HEAVY_MODEL}" \
  --language "${LANG_CODE}" \
  --allowed-origin-ports "${ALLOWED_PORTS}" \
  --piper-model "${ONNX_PATH}"
