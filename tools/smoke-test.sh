#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

set -euo pipefail

DAEMON_BIN="${DAEMON_BIN:-build/felsicd}"
PORT="${PORT:-0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-15}"

if [[ ! -x "$DAEMON_BIN" ]]; then
  echo "Error: felsicd binary not found or not executable at $DAEMON_BIN" >&2
  exit 1
fi

if [[ "$PORT" -le 0 ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
  elif command -v python >/dev/null 2>&1; then
    PORT="$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
  else
    PORT=$(( 20000 + (RANDOM % 20000) ))
    echo "Warning: python3 not found; falling back to pseudo-random port ${PORT} (set PORT=<n> to override)." >&2
  fi
fi

BASE="http://127.0.0.1:${PORT}"
LOG_FILE="$(mktemp -t felsicd-smoke.XXXXXX.log)"

"$DAEMON_BIN" --serve --port "$PORT" >"$LOG_FILE" 2>&1 &
PID=$!
cleanup() {
  kill "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  rm -f "$LOG_FILE"
}
trap cleanup EXIT

DEADLINE=$(( SECONDS + TIMEOUT_SEC ))
READY=0
while (( SECONDS < DEADLINE )); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "Error: felsicd exited prematurely. Log:" >&2
    cat "$LOG_FILE" >&2
    exit 1
  fi
  if curl -sf --max-time 2 "${BASE}/v1/system/gpus" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.2
done
if [[ "$READY" -ne 1 ]]; then
  echo "Error: felsicd did not become ready on ${BASE} within ${TIMEOUT_SEC}s. Log:" >&2
  cat "$LOG_FILE" >&2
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

# 4. Path-traversal guard on /v1/outputs/ (require explicit 400 or 403, not 404)
CODE="$(curl -s -o /dev/null -w '%{http_code}' --path-as-is "${BASE}/v1/outputs/../README.md")"
if [[ "$CODE" != "400" && "$CODE" != "403" ]]; then
  echo "Error: path traversal returned unexpected HTTP ${CODE} (expected 400 or 403)" >&2
  exit 1
fi
echo "[OK] /v1/outputs/ traversal guard rejected request (HTTP ${CODE})"

echo ""
echo "[PASS] felsicd smoke test succeeded on ${BASE}"
