#!/usr/bin/env bash
# iterate end-to-end: baseline -> data reflow -> auto retrain -> compare -> redeploy
# Produces iterate-report.json (override with E2E_ITERATE_REPORT).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PORT="${VISIONAGENT_ITERATE_PORT:-18081}"
RUN="${E2E_ITERATE_RUN_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/visionagent-e2e-iterate.XXXXXX")}"
REPORT="${E2E_ITERATE_REPORT:-$ROOT/iterate-report.json}"
mkdir -p "$RUN"

BIN="${VISIONAGENT_BIN:-}"
if [ -z "$BIN" ]; then
  if [ -x target/release/visionagent-api ]; then
    BIN=target/release/visionagent-api
  elif [ -x target/debug/visionagent-api ]; then
    BIN=target/debug/visionagent-api
  else
    echo "[iterate] building release binary"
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

echo "[iterate] run dir: $RUN (server pid=$SERVER_PID port=$PORT)"
python3 scripts/gen_toy_dataset.py --out "$RUN/dataset" --train "${E2E_TRAIN:-24}" --val "${E2E_VAL:-8}" --seed 777

python3 scripts/e2e_client.py \
  --base "http://127.0.0.1:$PORT" \
  --dataset-dir "$RUN/dataset" \
  --report "$REPORT" \
  --stage iterate \
  --baseline-epochs "${E2E_BASELINE_EPOCHS:-200}" \
  --verify-script scripts/verify_onnx.py

echo "[iterate] server log tail:"
tail -n 15 "$RUN/server.log" || true
echo "[iterate] comparison report: $REPORT"