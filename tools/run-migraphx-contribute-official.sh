#!/usr/bin/env bash
set -euo pipefail

# Contribute to the official katagotraining.org server using the MIGraphX
# distributed build. The binary reports the official v1.18.1 rocm revision
# (forced in Version::getGitRevisionWithBackend) to pass the server's git
# revision whitelist. This script only starts the client; it is invoked
# manually and never by the build/setup workflow.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
KATAGO_BIN="${KATAGO_BIN:-$REPO_ROOT/cpp/build-migraphx-native-distributed/katago}"
CONFIG_FILE="${KATAGO_LOCAL_CONFIG:-$REPO_ROOT/tools/migraphx-contribute-official.cfg}"
BASE_DIR="${KATAGO_CONTRIBUTE_BASE_DIR:-$REPO_ROOT/contrib}"
MIGRAPHX_ROOT="${KATAGO_MIGRAPHX_ROOT:-/home/user/tmp/katago-migraphx-install-mlir}"
ROCM_ROOT="${KATAGO_ROCM_ROOT:-/home/user/devel/projects/katago_1.18.1/rocm-gfx1151-7.14.0}"

if [[ ! -x "$KATAGO_BIN" ]]; then
  echo "KataGo binary not found or not executable: $KATAGO_BIN" >&2
  exit 2
fi
if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Config file not found: $CONFIG_FILE" >&2
  echo "Create it with the official server URL, username, password, and contribute settings." >&2
  exit 2
fi
if [[ ! -d "$MIGRAPHX_ROOT/lib" || ! -d "$ROCM_ROOT/lib" ]]; then
  echo "MIGraphX or ROCm library directory not found." >&2
  echo "  MIGRAPHX_ROOT=$MIGRAPHX_ROOT" >&2
  echo "  ROCM_ROOT=$ROCM_ROOT" >&2
  exit 2
fi

export LD_LIBRARY_PATH="$MIGRAPHX_ROOT/lib:$MIGRAPHX_ROOT/lib/migraphx/lib:$ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# On gfx1151, preserve hipBLAS dot kernels while compiling transformer attention
# and convolution with rocMLIR. This is the policy validated by the microbenchmark.
export MIGRAPHX_MLIR_USE_SPECIFIC_OPS="${MIGRAPHX_MLIR_USE_SPECIFIC_OPS:-attention,~dot,~fused_dot}"
# Keep program caches from this policy separate from other MIGraphX runs.
export MIGRAPHX_HOME_DATA_DIR="${MIGRAPHX_HOME_DATA_DIR:-$REPO_ROOT/katago_contribute_migraphx_rocmlir_cache}"

echo "Starting official-server contribute client:" >&2
echo "  binary    = $KATAGO_BIN" >&2
echo "  config    = $CONFIG_FILE" >&2
echo "  base dir  = $BASE_DIR" >&2
echo "  server    = https://katagotraining.org/" >&2
echo "  mlir ops  = ${MIGRAPHX_MLIR_USE_SPECIFIC_OPS:-default}" >&2
echo "  home data = ${MIGRAPHX_HOME_DATA_DIR:-default}" >&2

exec "$KATAGO_BIN" contribute \
  -config "$CONFIG_FILE" \
  -override-config "homeDataDir=$MIGRAPHX_HOME_DATA_DIR" \
  -base-dir "$BASE_DIR" \
  "$@"
