#!/usr/bin/env bash
# detect end-to-end: dataset -> train -> evaluate -> export ONNX -> deploy -> detect
# Produces e2e-report.json (override with E2E_REPORT).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT="${VISIONAGENT_PORT:-18080}"
RUN="${E2E_RUN_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/visionagent-e2e-detect.XXXXXX")}"
REPORT="${E2E_REPORT:-$ROOT/e2e-report.json}"
mkdir -p "$RUN"

BIN="${VISIONAGENT_BIN:-}"
if [ -z "$BIN" ]; then
  if [ -x target/release/visionagent-api ]; then
    BIN=target/release/visionagent-api
  elif [ -x target/debug/visionagent-api ]; then
    BIN=target/debug/visionagent-api
  else
    echo "[e2e] building release binary (cargo build --release -p visionagent-api)"
    cargo build --release -p visionagent-api
    BIN=target/release/visionagent-api
  fi
fi

export VISIONAGENT_DATA_DIR="$RUN/data"
export VISIONAGENT_ARTIFACTS_DIR="$RUN/artifacts"
export VISIONAGENT_ADDR="127.0.0.1:$PORT"
"$BIN" >"$RUN/server.log" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "[e2e] run dir: $RUN (server pid=$SERVER_PID port=$PORT)"
python3 scripts/gen_toy_dataset.py --out "$RUN/dataset" --train "${E2E_TRAIN:-36}" --val "${E2E_VAL:-12}"

python3 scripts/e2e_client.py \
  --base "http://127.0.0.1:$PORT" \
  --dataset-dir "$RUN/dataset" \
  --report "$REPORT" \
  --stage detect \
  --epochs "${E2E_EPOCHS:-400}" \
  --verify-script scripts/verify_onnx.py

echo "[e2e] server log tail:"
tail -n 15 "$RUN/server.log" || true
echo "[e2e] report: $REPORT"
python3 - "$REPORT" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
c = r.get("checks", {})
print(f"[e2e] status={r['status']} duration={r.get('duration_s')}s model={r.get('model_id')} "
      f"mAP@0.5={c.get('train', {}).get('metrics', {}).get('map50')} "
      f"detections={c.get('detect', {}).get('with_detections')}/{c.get('detect', {}).get('images')}")
PY