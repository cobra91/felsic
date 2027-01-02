#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.
#
# Builds the zero-dependency Rust TinyASR shared library (libtinyasr.so / .dylib, Apache-2.0)
# and downloads verified INT4 models from TelegramMessenger/TinyASR into models/tinyasr/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${ROOT_DIR}/models/tinyasr"
SRC_DIR="${OUT_DIR}/_src_tinyasr"
MODELS=("fr-de.tzf.gz" "en.tzf.gz")
SKIP_BUILD=0
SKIP_MODELS=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]
  --out-dir <dir>     Output directory (default: models/tinyasr)
  --models "<list>"   Space-separated .tzf.gz model files (default: "fr-de.tzf.gz en.tzf.gz")
  --skip-build        Skip building libtinyasr shared library
  --skip-models       Skip downloading Hugging Face models
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      if [[ $# -lt 2 ]]; then echo "Missing value for --out-dir" >&2; usage; exit 1; fi
      OUT_DIR="$2"; SRC_DIR="${OUT_DIR}/_src_tinyasr"; shift 2 ;;
    --models)
      if [[ $# -lt 2 ]]; then echo "Missing value for --models" >&2; usage; exit 1; fi
      read -r -a MODELS <<< "$2"; shift 2 ;;
    --skip-build)  SKIP_BUILD=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
SRC_DIR="${OUT_DIR}/_src_tinyasr"

TMP_CLEANUP=""
trap 'if [[ -n "${TMP_CLEANUP}" ]]; then rm -f "${TMP_CLEANUP}"; fi' EXIT

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  if ! command -v rustc >/dev/null 2>&1; then
    echo "[ERROR] rustc not found in PATH. Install Rust (https://rustup.rs) first." >&2
    exit 1
  fi
  if [[ ! -d "${SRC_DIR}/.git" ]]; then
    echo "[TinyASR] Cloning https://github.com/dkaraush/tinyasr.git ..."
    git clone --depth 1 https://github.com/dkaraush/tinyasr.git "${SRC_DIR}"
  else
    echo "[TinyASR] Updating ${SRC_DIR} ..."
    git -C "${SRC_DIR}" pull --ff-only || true
  fi

  EXT="so"
  if [[ "$(uname -s)" == "Darwin" ]]; then EXT="dylib"; fi
  LIB_OUT="${OUT_DIR}/libtinyasr.${EXT}"
  echo "[TinyASR] Compiling zero-dependency Rust cdylib -> ${LIB_OUT} ..."
  (
    cd "${SRC_DIR}"
    rustc --edition 2024 --crate-name tinyasr --crate-type cdylib \
      -C opt-level=3 -C lto=thin -C codegen-units=1 -C panic=abort \
      --cfg 'feature="std"' --cfg 'feature="c-api"' \
      src/lib.rs -o "${LIB_OUT}"
  )
  ls -lh "${LIB_OUT}"
fi

if [[ "${SKIP_MODELS}" -eq 0 ]]; then
  BASE_URL="https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
  ALL_FILES=("silero_vad.onnx.gz" "tinylid.bin.gz" "${MODELS[@]}")
  for f in "${ALL_FILES[@]}"; do
    dst="${OUT_DIR}/${f%.gz}"
    if [[ -s "${dst}" ]]; then
      echo "[TinyASR] Already present: ${dst}"
      continue
    fi
    echo "[TinyASR] Downloading ${f} -> ${dst} ..."
    tmp="${dst}.tmp"
    TMP_CLEANUP="${tmp}"
    curl -sSfL "${BASE_URL}/${f}" | gzip -d > "${tmp}"
    if [[ ! -s "${tmp}" ]]; then
      rm -f "${tmp}"
      TMP_CLEANUP=""
      echo "[ERROR] Downloaded file is empty: ${f}" >&2
      exit 1
    fi
    mv "${tmp}" "${dst}"
    TMP_CLEANUP=""
  done
fi

echo ""
echo "[OK] TinyASR ready in ${OUT_DIR}"
echo "Launch felsicd with native zero-Python streaming STT:"
echo "  ./build-cuda/felsicd --serve --tinyasr-dir \"${OUT_DIR}\" --tinyasr-lang fr"
