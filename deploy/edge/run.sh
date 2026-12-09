#!/usr/bin/env bash
# Run the bundled API on an aarch64 edge board.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VISIONAGENT_DATA_DIR="${VISIONAGENT_DATA_DIR:-$HERE/data}"
export VISIONAGENT_ARTIFACTS_DIR="${VISIONAGENT_ARTIFACTS_DIR:-$HERE/data/artifacts}"
export VISIONAGENT_ADDR="${VISIONAGENT_ADDR:-0.0.0.0:8080}"
if [ -f "$HERE/conf/config.env" ]; then
  # shellcheck disable=SC1091
  set -a && . "$HERE/conf/config.env" && set +a
fi
mkdir -p "$VISIONAGENT_DATA_DIR" "$VISIONAGENT_ARTIFACTS_DIR" "$HERE/logs"
echo "[run] addr=$VISIONAGENT_ADDR data=$VISIONAGENT_DATA_DIR"
exec "$HERE/bin/visionagent-api" 2>&1 | tee -a "$HERE/logs/visionagent.log"