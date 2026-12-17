#!/usr/bin/env bash
# Smoke-test the frozen backend (packaging/dist/sentinel-backend) the way the desktop app
# starts it: spawn the launcher, poll /health, assert status ok|degraded, print the model
# table, kill it. Bash twin of packaging/smoke_backend.ps1 (Windows). Used by
# .github/workflows/build-windows.yml right after the freeze; runs on a developer Mac too:
#
#     packaging/smoke_backend.sh                                  # models from <repo>/models
#     SENTINEL_MODELS_DIR=/path/models SMOKE_PORT=8765 SMOKE_TIMEOUT=300 packaging/smoke_backend.sh
#
# REQUIRE_VALIDATED=1 additionally demands status 'ok' (brain_triage loaded) — CI sets it when
# the MODEL_BUNDLE_URL bundle was restored, so a bundle the frozen backend cannot load never
# ships silently. Nothing is written outside a throw-away SENTINEL_DATA_DIR.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXE="${SMOKE_EXE:-$ROOT/packaging/dist/sentinel-backend/sentinel-backend}"   # SMOKE_EXE: test a backend taken from an installer
PORT="${SMOKE_PORT:-8765}"
TIMEOUT_S="${SMOKE_TIMEOUT:-300}"   # first launch of a FRESH bundle can exceed 120 s (macOS verifies every dylib once; a warm launch answers in ~20 s)
PY="${PYTHON:-python3}"
[ -x "$EXE" ] || { echo "ERROR: $EXE not found — run packaging/build_backend.sh first" >&2; exit 1; }

DATA_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sentinel-smoke-data.XXXXXX")"
LOG="$DATA_DIR/backend-smoke.log"
HEALTH="$DATA_DIR/health.json"

export SENTINEL_DEV_INSECURE=1                       # /health is public; no admin bootstrap needed
export SENTINEL_OFFLINE=1                            # hospital posture: the bundle only, never a download
export SENTINEL_DATA_DIR="$DATA_DIR"
export SENTINEL_MODELS_DIR="${SENTINEL_MODELS_DIR:-$ROOT/models}"
echo "smoke: $EXE --host 127.0.0.1 --port $PORT  (models: $SENTINEL_MODELS_DIR, data: $DATA_DIR)"

# The machine fingerprint every licence is bound to: the packaged program must print the same
# 64 hexadecimal characters at every start (a random network node once made it change).
fp1="$("$EXE" --print-fingerprint 2>/dev/null | tail -n 1)"
fp2="$("$EXE" --print-fingerprint 2>/dev/null | tail -n 1)"
fp3="$("$EXE" --print-fingerprint 2>/dev/null | tail -n 1)"
if ! printf '%s' "$fp1" | grep -Eq '^[0-9a-f]{64}$'; then
  echo "ERROR: --print-fingerprint did not print a fingerprint" >&2; exit 1
fi
if [ "$fp1" != "$fp2" ] || [ "$fp1" != "$fp3" ]; then
  echo "ERROR: the machine fingerprint changed between starts of the packaged program" >&2; exit 1
fi
echo "  fingerprint stable over three starts; built from: $("$EXE" --print-fingerprint-sources 2>/dev/null | tail -n 1)"

# Local recovery of administrator access (admin guide, "User management"). A data folder without
# a database is what the command meets when it is run from another user account or folder: it
# must refuse (exit code 2) and create nothing, never report success on a database it just made.
refuse_rc=0
"$EXE" --reset-admin-password >/dev/null 2>&1 || refuse_rc=$?
if [ "$refuse_rc" != "2" ] || [ -e "$DATA_DIR/sentinel.db" ]; then
  echo "ERROR: --reset-admin-password on an empty data folder: exit code $refuse_rc (expected 2) or a database was created" >&2; exit 1
fi
echo "  recovery refuses a data folder without a database"

"$EXE" --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
PID=$!
# every process started from this executable: the server and, on macOS/Linux, the helper
# processes Python's multiprocessing starts by running the same program again
backend_pids() { pgrep -f "$EXE" 2>/dev/null || true; }
cleanup() {
  kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true
  for p in $(backend_pids); do kill -9 "$p" 2>/dev/null || true; done
}
trap cleanup EXIT

deadline=$(( $(date +%s) + TIMEOUT_S ))
answered=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "ERROR: backend exited before /health answered" >&2; tail -n 80 "$LOG" >&2; exit 1
  fi
  if curl -fsS -m 5 "http://127.0.0.1:$PORT/health" -o "$HEALTH" 2>/dev/null; then answered=1; break; fi
  sleep 3
done
if [ "$answered" != 1 ]; then
  echo "ERROR: /health did not answer within ${TIMEOUT_S}s" >&2; tail -n 80 "$LOG" >&2; exit 1
fi

"$PY" - "$HEALTH" "${REQUIRE_VALIDATED:-0}" <<'EOF'
import json, sys
h = json.load(open(sys.argv[1]))
print(f"status={h.get('status')} version={h.get('version')} offline={h.get('offline')} device={h.get('device')}")
for key, m in (h.get('models') or {}).items():
    print(f"  {key:20s} {'loaded' if m.get('loaded') else 'NOT loaded':10s} {m.get('reason', '')}")
assert h.get('status') in ('ok', 'degraded'), f"unexpected /health status: {h.get('status')!r}"
# Compressed pixel data: a frozen build can silently lose a decoder library or its plug-in
# metadata. The backend decodes one synthetic image per family (src/utils/dicom_selftest.py).
dec = h.get('dicom_decoders') or {}
for name, result in (dec.get('syntaxes') or {}).items():
    print(f"  decoder {name:20s} {result}")
assert dec.get('ok') is True, f"the frozen backend cannot decode compressed DICOM pixel data: {dec}"
if sys.argv[2] == '1':
    assert h.get('status') == 'ok', "validated triage model was restored but /health is not 'ok' (brain_triage did not load)"
EOF

# One process imported the server, and nothing is left behind. A packaged program is its own
# Python interpreter: a multiprocessing helper (the resource tracker that logging asks for) is
# started by running the program again. If that call reaches the server start-up it opens the
# database a second time and asks for a helper of its own, for ever, also after the server has
# stopped (run_server.py: _serve_multiprocessing_helper).
sleep 3
inits="$(grep -c 'Database initialized' "$LOG" || true)"
if [ "$inits" != "1" ]; then
  echo "ERROR: the server start-up ran $inits times (expected 1): a helper process re-ran the server" >&2
  tail -n 40 "$LOG" >&2; exit 1
fi
kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true
sleep 6
left="$(backend_pids | wc -l | tr -d ' ')"
if [ "$left" != "0" ]; then
  echo "ERROR: $left process(es) of the backend are still running after it was stopped" >&2
  tail -n 40 "$LOG" >&2; exit 1
fi
if grep -q 'unrecognized arguments' "$LOG"; then
  echo "ERROR: a helper call reached the server's argument parser" >&2; tail -n 40 "$LOG" >&2; exit 1
fi
echo "  one start-up, no process left behind"

# Now the data folder holds the database the server made: the packaged program must recover
# administrator access on its own, without starting a server. The one-time password is not shown.
recover_out="$("$EXE" --reset-admin-password 2>/dev/null)" || {
  echo "ERROR: --reset-admin-password failed in the packaged program" >&2; exit 1; }
case "$recover_out" in
  *"ADMINISTRATOR ACCESS RECOVERED"*) echo "  administrator recovery command works in the packaged program" ;;
  *) echo "ERROR: --reset-admin-password did not recover an administrator account" >&2; exit 1 ;;
esac
echo "SMOKE OK"
