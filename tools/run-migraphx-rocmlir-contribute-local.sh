#!/usr/bin/env bash
set -euo pipefail

# Opt-in wrapper for the rocMLIR-enabled MIGraphX build. It does not start a
# contribution by itself; it delegates to the normal local-contribute launcher
# only when this script is invoked.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

export KATAGO_BIN="${KATAGO_BIN:-$REPO_ROOT/cpp/build-migraphx-mlir-distributed/katago}"
export KATAGO_MIGRAPHX_ROOT="${KATAGO_MIGRAPHX_ROOT:-/tmp/katago-migraphx-install-mlir}"
# On gfx1151, preserve hipBLAS dot kernels while compiling transformer attention
# and convolution with rocMLIR. This is the policy validated by the microbenchmark.
export MIGRAPHX_MLIR_USE_SPECIFIC_OPS="${MIGRAPHX_MLIR_USE_SPECIFIC_OPS:-attention,~dot,~fused_dot}"
# Prevent reuse of programs produced by a non-MLIR or different MLIR policy.
export MIGRAPHX_HOME_DATA_DIR="${MIGRAPHX_HOME_DATA_DIR:-$REPO_ROOT/katago_contribute_migraphx_rocmlir_cache}"

exec "$REPO_ROOT/tools/run-migraphx-contribute-local.sh" "$@"
