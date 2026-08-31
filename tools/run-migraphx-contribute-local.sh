#!/usr/bin/env bash
set -euo pipefail

# Start the locally deployed KataGo server with the distributed MIGraphX build.
# This script is intentionally not invoked by the build/setup workflow.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
KATAGO_BIN="${KATAGO_BIN:-$REPO_ROOT/cpp/build-migraphx-distributed/katago}"
CONFIG_FILE="${KATAGO_LOCAL_CONFIG:-$REPO_ROOT/tools/migraphx-contribute-local.cfg}"
BASE_DIR="${KATAGO_CONTRIBUTE_BASE_DIR:-$REPO_ROOT/katago_contribute_migraphx_local}"
MIGRAPHX_ROOT="${KATAGO_MIGRAPHX_ROOT:-/tmp/katago-migraphx-install-legacy}"
ROCM_ROOT="${KATAGO_ROCM_ROOT:-/home/carton/devel/projects/katago_1.18.1/rocm-gfx1151-7.14.0}"
MIGRAPHX_HOME_DATA_DIR="${MIGRAPHX_HOME_DATA_DIR:-}"
MIGRAPHX_MLIR_USE_SPECIFIC_OPS="${MIGRAPHX_MLIR_USE_SPECIFIC_OPS:-}"

if [[ ! -x "$KATAGO_BIN" ]]; then
  echo "KataGo binary not found or not executable: $KATAGO_BIN" >&2
  exit 2
fi
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Config file not found: $CONFIG_FILE" >&2
  echo "Copy tools/migraphx-contribute-local.cfg.example and fill in the password." >&2
  exit 2
fi
if grep -q 'REPLACE_WITH_LOCAL_SERVER_PASSWORD' "$CONFIG_FILE"; then
  echo "Please fill in the local server password in $CONFIG_FILE before running." >&2
  exit 2
fi
if [[ ! -d "$MIGRAPHX_ROOT/lib" || ! -d "$ROCM_ROOT/lib" ]]; then
  echo "MIGraphX or ROCm library directory not found." >&2
  echo "  MIGRAPHX_ROOT=$MIGRAPHX_ROOT" >&2
  echo "  ROCM_ROOT=$ROCM_ROOT" >&2
  exit 2
fi

export LD_LIBRARY_PATH="$MIGRAPHX_ROOT/lib:$MIGRAPHX_ROOT/lib/migraphx/lib:$ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MIGRAPHX_MLIR_USE_SPECIFIC_OPS

CONTRIBUTE_OVERRIDE_ARGS=()
if [[ -n "$MIGRAPHX_HOME_DATA_DIR" ]]; then
  CONTRIBUTE_OVERRIDE_ARGS=(-override-config "homeDataDir=$MIGRAPHX_HOME_DATA_DIR")
fi

echo "Starting local contribute client:" >&2
echo "  binary    = $KATAGO_BIN" >&2
echo "  config    = $CONFIG_FILE" >&2
echo "  base dir  = $BASE_DIR" >&2
echo "  server    = http://127.0.0.1:8000/" >&2
echo "  mlir ops  = ${MIGRAPHX_MLIR_USE_SPECIFIC_OPS:-default}" >&2
echo "  home data = ${MIGRAPHX_HOME_DATA_DIR:-default}" >&2

exec "$KATAGO_BIN" contribute -config "$CONFIG_FILE" -base-dir "$BASE_DIR" "${CONTRIBUTE_OVERRIDE_ARGS[@]}" "$@"
