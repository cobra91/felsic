#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build"
EXE="${BUILD_DIR}/felsicd"

HOST="${FELSIC_HOST:-127.0.0.1}"
PORT="${FELSIC_PORT:-8090}"
MODE="${FELSIC_MODE:-cross}"
STRATA_URL="${FELSIC_STRATA_URL:-}"
STRATA_API_KEY="${FELSIC_STRATA_API_KEY:-}"
DUPLEX_URL="${FELSIC_DUPLEX_URL:-}"
ENDPOINT="${FELSIC_ENDPOINT:-}"
KLEIN_DIT="${FELSIC_KLEIN_DIT:-}"
KLEIN_TE="${FELSIC_KLEIN_TE:-}"
KLEIN_VAE="${FELSIC_KLEIN_VAE:-}"
OUTPUT_DIR="${FELSIC_OUTPUT_DIR:-${REPO_ROOT}/outputs}"

if [[ -x "${REPO_ROOT}/build-strata/felsicd" ]]; then
  EXE="${REPO_ROOT}/build-strata/felsicd"
elif [[ ! -x "${EXE}" ]]; then
  echo "felsicd not found. Building with CUDA..."
  cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DFELSIC_ENABLE_CUDA=ON
  cmake --build "${BUILD_DIR}" --config Release -j
fi

ARGS=(
  --serve
  --host "${HOST}"
  --port "${PORT}"
  --mode "${MODE}"
  --logo-path "${REPO_ROOT}/assets/felsic-logo.png"
  --output-dir "${OUTPUT_DIR}"
)

if [[ -n "${STRATA_URL}" ]]; then
  ARGS+=(--strata-url "${STRATA_URL}")
fi

if [[ -n "${STRATA_API_KEY}" ]]; then
  export FELSIC_STRATA_API_KEY="${STRATA_API_KEY}"
fi

if [[ -n "${DUPLEX_URL}" ]]; then
  ARGS+=(--duplex-url "${DUPLEX_URL}")
fi

if [[ -n "${ENDPOINT}" ]]; then
  ARGS+=(--endpoint "${ENDPOINT}")
fi

if [[ -n "${KLEIN_DIT}" && -n "${KLEIN_TE}" && -n "${KLEIN_VAE}" ]]; then
  ARGS+=(
    --klein-dit "${KLEIN_DIT}"
    --klein-te "${KLEIN_TE}"
    --klein-vae "${KLEIN_VAE}"
  )
fi

if [[ -n "${FELSIC_H3_TE:-}" && -f "${FELSIC_H3_TE}" ]]; then
  H3_ARGS=()
  if [[ -n "${FELSIC_H3_IMG_DIT:-}" && -f "${FELSIC_H3_IMG_DIT}" && -n "${FELSIC_H3_IMG_VAE:-}" && -f "${FELSIC_H3_IMG_VAE}" ]]; then
    H3_ARGS+=(--h3-img-dit "${FELSIC_H3_IMG_DIT}" --h3-img-vae "${FELSIC_H3_IMG_VAE}")
  fi
  if [[ -n "${FELSIC_H3_VID_DIT:-}" && -f "${FELSIC_H3_VID_DIT}" && -n "${FELSIC_H3_VID_VAE:-}" && -f "${FELSIC_H3_VID_VAE}" ]]; then
    H3_ARGS+=(--h3-vid-dit "${FELSIC_H3_VID_DIT}" --h3-vid-vae "${FELSIC_H3_VID_VAE}")
  fi
  if [[ ${#H3_ARGS[@]} -gt 0 ]]; then
    ARGS+=(--h3-te "${FELSIC_H3_TE}" "${H3_ARGS[@]}")
    [[ -n "${FELSIC_H3_AUDIO_VAE:-}" && -f "${FELSIC_H3_AUDIO_VAE}" ]] && ARGS+=(--h3-audio-vae "${FELSIC_H3_AUDIO_VAE}")
    [[ -n "${FELSIC_FFMPEG:-}" && -f "${FELSIC_FFMPEG}" ]] && ARGS+=(--ffmpeg "${FELSIC_FFMPEG}")
  fi
fi

exec "${EXE}" "${ARGS[@]}"
