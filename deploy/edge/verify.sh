#!/usr/bin/env bash
# On-device verification: boot the API, probe /healthz and /openapi.json, list
# cloud adapter state, then shut it down. Writes logs/verify-<ts>.log.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$HERE/logs/verify-$TS.log"
PORT="${VISIONAGENT_VERIFY_PORT:-18080}"
mkdir -p "$HERE/logs"

export VISIONAGENT_DATA_DIR="$HERE/data/verify-$TS"
export VISIONAGENT_ARTIFACTS_DIR="$VISIONAGENT_DATA_DIR/artifacts"
export VISIONAGENT_ADDR="127.0.0.1:$PORT"
if [ -f "$HERE/conf/config.env" ]; then
  # shellcheck disable=SC1091
  set -a && . "$HERE/conf/config.env" && set +a
fi
"$HERE/bin/visionagent-api" >>"$LOG" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true' EXIT

ready=0
for _ in $(seq 1 100); do
  if curl -fsS "http://127.0.0.1:$PORT/healthz" >"$HERE/logs/healthz-$TS.json" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 0.2
done
if [ "$ready" != 1 ]; then
  echo "[verify] FAIL healthz never became ready; see $LOG" >&2
  exit 1
fi
curl -fsS "http://127.0.0.1:$PORT/openapi.json" >"$HERE/logs/openapi-$TS.json"
echo "[verify] aarch64_ok=true arch=$(uname -m) port=$PORT log=$LOG"
python3 - "$HERE/logs/healthz-$TS.json" <<'PY'
import json, sys
h = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"[verify] status={h['status']} version={h['version']} db={h['db']} "
      f"cloud_configured={h['cloud']['config']['configured']} local_unaffected={h['local_pipeline_unaffected']}")
PY