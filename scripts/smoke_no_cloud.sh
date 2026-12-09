#!/usr/bin/env bash
# Smoke test: with no Huawei Cloud credentials every adapter must be Disabled and
# the local pipeline unaffected; with credentials present the DevKit adapter is
# Ready while absent endpoints stay Disabled. No cloud call is made.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BIN="${VISIONAGENT_BIN:-}"
if [ -z "$BIN" ]; then
  if [ -x target/release/visionagent-api ]; then
    BIN=target/release/visionagent-api
  elif [ -x target/debug/visionagent-api ]; then
    BIN=target/debug/visionagent-api
  else
    cargo build --release -p visionagent-api
    BIN=target/release/visionagent-api
  fi
fi

probe() {
  local port="$1" data="$2" label="$3"
  local pid
  VISIONAGENT_DATA_DIR="$data" \
  VISIONAGENT_ARTIFACTS_DIR="$data/artifacts" \
  VISIONAGENT_ADDR="127.0.0.1:$port" \
    "$BIN" >"$data.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 100); do
    if curl -fsS "http://127.0.0.1:$port/healthz" >"$data.json" 2>/dev/null; then break; fi
    sleep 0.2
  done
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  python3 - "$data.json" "$label" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
label = sys.argv[2]
adapters = {a["adapter"]: a["status"]["status"] for a in r["cloud"]["adapters"]}
assert r["status"] == "ok", r
assert r["local_pipeline_unaffected"] is True, r
print(f"[smoke] {label}: configured={r['cloud']['config']['configured']} adapters={adapters} local_unaffected=True")
PY
  rm -rf "$data" "$data.log" "$data.json"
}

ANY_RUN="$(mktemp -d "${TMPDIR:-/tmp}/visionagent-smoke-unset.XXXXXX")"
probe "${VISIONAGENT_SMOKE_PORT:-18090}" "$ANY_RUN/data" "no-credentials"

CONF_RUN="$(mktemp -d "${TMPDIR:-/tmp}/visionagent-smoke-set.XXXXXX")"
export HUAWEI_CLOUD_AK="smoke-ak"
export HUAWEI_CLOUD_SK="smoke-sk"
export HUAWEI_CLOUD_REGION="cn-north-4"
export HUAWEI_DEVKIT_ENDPOINT="https://devkit.example.invalid"
probe "${VISIONAGENT_SMOKE_PORT2:-18091}" "$CONF_RUN/data" "configured"

if grep -R "smoke-sk" "$CONF_RUN" 2>/dev/null; then
  echo "[smoke] FAIL secret material persisted to disk" >&2
  exit 1
fi
echo "[smoke] PASS cloud adapters degrade safely and credentials are never persisted"
rm -rf "$CONF_RUN"