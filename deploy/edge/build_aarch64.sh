#!/usr/bin/env bash
# Cross-build the VisionAgent API for aarch64 edge boards (RK3588 / OrangePi 5B /
# OrangePi AI Pro) and emit a self-contained run package.
#
# Output: dist/visionagent-aarch64-<version>.tar.gz (+ .sha256, build-report.json)
# Requires: rustup target aarch64-unknown-linux-gnu + aarch64 GCC toolchain.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

TARGET="aarch64-unknown-linux-gnu"
VERSION="${VISIONAGENT_VERSION:-0.1.0}"
OUT="${EDGE_OUT_DIR:-$ROOT/dist}"
LINKER="${AARCH64_LINKER:-aarch64-linux-gnu-gcc}"
AR="${AARCH64_AR:-aarch64-linux-gnu-gcc-ar}"
mkdir -p "$OUT"

echo "[edge] target=$TARGET version=$VERSION out=$OUT"
if ! rustup target list --installed 2>/dev/null | grep -qx "$TARGET"; then
  echo "[edge] rustup target add $TARGET"
  rustup target add "$TARGET"
fi
if ! command -v "$LINKER" >/dev/null 2>&1; then
  echo "[edge] FAIL cross linker $LINKER not found (install gcc-aarch64-linux-gnu)" >&2
  exit 1
fi

export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$LINKER"
export CC_aarch64_unknown_linux_gnu="$LINKER"
if command -v "$AR" >/dev/null 2>&1; then
  export AR_aarch64_unknown_linux_gnu="$AR"
fi

cargo build --release --target "$TARGET" -p visionagent-api
BIN="target/$TARGET/release/visionagent-api"
[ -x "$BIN" ] || { echo "[edge] FAIL $BIN missing" >&2; exit 1; }

if command -v file >/dev/null 2>&1; then
  if ! file "$BIN" | grep -Eq "ARM aarch64"; then
    echo "[edge] FAIL binary is not aarch64: $(file "$BIN")" >&2
    exit 1
  fi
  BIN_ARCH="$(file -b "$BIN")"
else
  BIN_ARCH="file(1) unavailable"
fi

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/visionagent-edge.XXXXXX")"
PKG="visionagent-aarch64-$VERSION"
mkdir -p "$STAGE/$PKG/bin" "$STAGE/$PKG/conf" "$STAGE/$PKG/models" "$STAGE/$PKG/logs"

cp "$BIN" "$STAGE/$PKG/bin/visionagent-api"
chmod 0755 "$STAGE/$PKG/bin/visionagent-api"
cp deploy/edge/run.sh "$STAGE/$PKG/run.sh"
cp deploy/edge/verify.sh "$STAGE/$PKG/verify.sh"
chmod 0755 "$STAGE/$PKG/run.sh" "$STAGE/$PKG/verify.sh"
cp deploy/edge/config.env.example "$STAGE/$PKG/conf/config.env.example"

# runtime note: the portable ONNX-graph runtime is compiled in; no extra .so is
# required on the board. Model artifacts are pulled from the API (export/deploy)
# or dropped into models/ and referenced by absolute path.
cat >"$STAGE/$PKG/models/README.txt" <<'TXT'
Drop model artifacts here (weights.json + model.onnx) when the device runs
offline. Online deployments are recorded by the API in the deployments table
and reference the artifact directory directly.
TXT

cat >"$STAGE/$PKG/MANIFEST.json" <<JSON
{
  "package": "$PKG",
  "target": "$TARGET",
  "version": "$VERSION",
  "built_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "linker": "$LINKER",
  "binary_arch": $(python3 - "$BIN_ARCH" <<'PY'
import json, sys
print(json.dumps(sys.argv[1]))
PY
),
  "devices": ["rk3588", "orangepi-5b", "orangepi-ai-pro"],
  "contents": ["bin/visionagent-api", "run.sh", "verify.sh", "conf/config.env.example", "models/", "logs/"],
  "default_port": 8080
}
JSON

TARBALL="$OUT/$PKG.tar.gz"
tar -czf "$TARBALL" -C "$STAGE" "$PKG"
SHA="$(sha256sum "$TARBALL" | awk '{print $1}')"
echo "$SHA  $(basename "$TARBALL")" >"$OUT/$PKG.tar.gz.sha256"
SIZE="$(stat -c %s "$TARBALL" 2>/dev/null || echo 0)"
rm -rf "$STAGE"

cat >"$OUT/build-report.json" <<JSON
{
  "cross_build_ok": true,
  "target": "$TARGET",
  "version": "$VERSION",
  "binary": "$BIN",
  "binary_arch": $(python3 - "$BIN_ARCH" <<'PY'
import json, sys
print(json.dumps(sys.argv[1]))
PY
),
  "package": "$TARBALL",
  "package_bytes": $SIZE,
  "sha256": "$SHA",
  "linker": "$LINKER",
  "built_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "devices": ["rk3588", "orangepi-5b", "orangepi-ai-pro"]
}
JSON

echo "[edge] cross_build_ok=true"
echo "[edge] package: $TARBALL ($SIZE bytes)"
echo "[edge] sha256:  $SHA"
echo "[edge] report:  $OUT/build-report.json"
echo "[edge] on device: tar -xzf $PKG.tar.gz && cd $PKG && ./verify.sh && ./run.sh"