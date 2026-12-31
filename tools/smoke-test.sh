#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

set -euo pipefail

DAEMON_BIN="${DAEMON_BIN:-build/felsicd}"
PORT="${PORT:-18099}"
BASE="http://127.0.0.1:${PORT}"

if [[ ! -x "$DAEMON_BIN" ]]; then
  echo "Error: felsicd binary not found or not executable at $DAEMON_BIN" >&2
  exit 1
fi

"$DAEMON_BIN" --serve --port "$PORT" >/dev/null 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true' EXIT

READY=0
for _ in $(seq 1 30); do
  if curl -sf "${BASE}/v1/system/gpus" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.2
done
if [[ "$READY" -ne 1 ]]; then
  echo "Error: felsicd did not become ready on ${BASE} within 6s" >&2
  exit 1
fi

# 1. /v1/system/gpus + X-Felsic-Attribution header
HEADERS="$(curl -sfD - -o /dev/null "${BASE}/v1/system/gpus")"
echo "$HEADERS" | grep -iq '^X-Felsic-Attribution:' || { echo "Missing X-Felsic-Attribution header" >&2; exit 1; }
echo "[OK] /v1/system/gpus (200, attribution present)"

# 2. /v1/models
curl -sf "${BASE}/v1/models" >/dev/null
echo "[OK] /v1/models (200)"

# 3. /v1/jobs
curl -sf "${BASE}/v1/jobs" >/dev/null
echo "[OK] /v1/jobs (200)"

# 4. Path-traversal guard on /v1/outputs/
CODE="$(curl -s -o /dev/null -w '%{http_code}' --path-as-is "${BASE}/v1/outputs/../../README.md")"
if [[ "$CODE" != "400" && "$CODE" != "403" && "$CODE" != "404" ]]; then
  echo "Error: path traversal returned unexpected HTTP ${CODE}" >&2
  exit 1
fi
echo "[OK] /v1/outputs/ traversal guard rejected request (HTTP ${CODE})"

echo ""
echo "[PASS] felsicd smoke test succeeded on ${BASE}"
