#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DESKTOP_DIR="${REPO_ROOT}/desktop"
BUNDLE="${1:-}"

if [[ -d "${HOME}/.cargo/bin" ]]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

echo "[1/3] Building felsicd daemon (CUDA)..."
cmake -S "${REPO_ROOT}" -B "${REPO_ROOT}/build" -DCMAKE_BUILD_TYPE=Release -DFELSIC_ENABLE_CUDA=ON -DFELSIC_BUILD_TESTS=ON
cmake --build "${REPO_ROOT}/build" --config Release -j

echo "[2/3] Installing desktop dependencies..."
cd "${DESKTOP_DIR}"
if [[ ! -d node_modules ]]; then
  npm install
fi

echo "[3/3] Building native Tauri v2 app..."
if [[ "${BUNDLE}" == "--bundle" ]]; then
  npm run bundle
else
  npm run build
fi

echo ""
echo "Built successfully: ${DESKTOP_DIR}/src-tauri/target/release/felsic-studio"
