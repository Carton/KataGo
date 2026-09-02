#!/usr/bin/env bash
set -uo pipefail

# Finite, offline correctness regression suite for the gfx1151 MIGraphX + rocMLIR build.
# This script never starts `katago contribute` and never connects to a KataGo server.
#
# Default usage:
#   ./tools/run-migraphx-correctness-regression.sh
#
# Common overrides:
#   KATAGO_MODEL=/path/to/model.bin.gz \
#   KATAGO_BIN=/path/to/migraphx/katago \
#   ROCM_KATAGO_BIN=/path/to/official/rocm/katago \
#   ./tools/run-migraphx-correctness-regression.sh
#
# Set SKIP_ROCM_REFERENCE=1 when the official ROCm binary is unavailable.
# Set SKIP_KNOWN_XFAIL=1 to omit the known 9x9-buffer FP16 diagnostic.
# Set SKIP_BATCH_SHAPE_DIAGNOSTICS=1 to omit the true static-batch-1 9x9/13x13 observations.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

KATAGO_BIN="${KATAGO_BIN:-$REPO_ROOT/cpp/build-migraphx-native-distributed/katago}"
KATAGO_MODEL="${KATAGO_MODEL:-$REPO_ROOT/katago_contribute_migraphx_local/kata1/models/kata1-tf3-b11c768-s11001M-d5973M.bin.gz}"
MIGRAPHX_ROOT="${KATAGO_MIGRAPHX_ROOT:-/home/user/tmp/katago-migraphx-install-mlir}"
ROCM_ROOT="${KATAGO_ROCM_ROOT:-/home/user/devel/projects/katago_1.18.1/rocm-gfx1151-7.14.0}"
ROCM_KATAGO_BIN="${ROCM_KATAGO_BIN:-/home/user/devel/projects/katago_1.18.1/katago-1.18.1-rocm7.14.0/katago}"

NN_BATCH_SIZE="${NN_BATCH_SIZE:-10}"
MIGRAPHX_CACHE_DIR="${MIGRAPHX_CACHE_DIR:-$REPO_ROOT/katago_contribute_migraphx_rocmlir_cache}"
MIGRAPHX_MLIR_USE_SPECIFIC_OPS="${MIGRAPHX_MLIR_USE_SPECIFIC_OPS:-attention,~dot,~fused_dot}"
SKIP_ROCM_REFERENCE="${SKIP_ROCM_REFERENCE:-0}"
SKIP_KNOWN_XFAIL="${SKIP_KNOWN_XFAIL:-0}"
SKIP_BATCH_SHAPE_DIAGNOSTICS="${SKIP_BATCH_SHAPE_DIAGNOSTICS:-0}"

# The cross-backend comparison reports sums of squared errors over 254 positions
# (and all policy points). These defaults are deliberately much looser than the
# validated result while still catching a materially wrong graph.
CROSS_WIN_SQUERR_MAX="${CROSS_WIN_SQUERR_MAX:-1e-6}"
CROSS_SCORE_SQUERR_MAX="${CROSS_SCORE_SQUERR_MAX:-1e-4}"
CROSS_POLICY_SQUERR_MAX="${CROSS_POLICY_SQUERR_MAX:-1e-6}"

RUN_STAMP="$(date '+%Y%m%d-%H%M%S')"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/benchmark-results/migraphx-correctness-$RUN_STAMP}"
TMP_ROOT="$(mktemp -d /tmp/katago-migraphx-correctness.XXXXXX)"

cleanup() {
  rm -rf -- "$TMP_ROOT"
}
trap cleanup EXIT

usage() {
  cat <<'EOF'
Usage: ./tools/run-migraphx-correctness-regression.sh [--list|--help]

Runs the finite offline MIGraphX correctness suite. It does not run contribute.
Results are written under benchmark-results/migraphx-correctness-TIMESTAMP/.

Options:
  --list  Print the test matrix without running it.
  --help  Print this help.
EOF
}

list_tests() {
  cat <<'EOF'
Required gates:
  01 base-runtests
  02 tiny-nn
  03 FP16 full batching (2856 positions)
  04 FP32 full batching (2856 positions)
  05 backend absolute reference (512 positions)
  06 FP16 all-symmetry canary
  07 FP32 all-symmetry canary
  08 testgpuerror 19 quick
  09 testgpuerror rectangle quick
  10 testgpuerror 13 quick
  11 testgpuerror 10x14 quick
  12 testgpuerror 9 FP32-only quick

Known diagnostic:
  13 testgpuerror 9 FP16 quick (expected failure on current gfx1151 build)
  14 testgpuerror 9 FP16 quick, true static batch 1 (observation; baseline not established)
  15 testgpuerror 13 FP16 quick, true static batch 1 (observation; baseline not established)

Official ROCm comparisons (unless SKIP_ROCM_REFERENCE=1):
  16 official ROCm 9 FP16/FP32 quick
  17 official ROCm FP32 reference generation
  18 MIGraphX FP32 vs official ROCm FP32 comparison

Coverage observation:
  runnnlayertests (currently reports 0 MIGraphX configurations; not counted as a pass)
EOF
}

if [[ ${1:-} == "--help" ]]; then
  usage
  exit 0
elif [[ ${1:-} == "--list" ]]; then
  list_tests
  exit 0
elif [[ $# -ne 0 ]]; then
  usage >&2
  exit 2
fi

require_file() {
  local path="$1"
  local description="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing $description: $path" >&2
    exit 2
  fi
}

require_executable() {
  local path="$1"
  local description="$2"
  if [[ ! -x "$path" ]]; then
    echo "Missing or non-executable $description: $path" >&2
    exit 2
  fi
}

require_executable "$KATAGO_BIN" "MIGraphX KataGo binary"
require_file "$KATAGO_MODEL" "KataGo model"
if [[ ! -d "$MIGRAPHX_ROOT/lib" || ! -d "$ROCM_ROOT/lib" ]]; then
  echo "MIGraphX or ROCm library directory is missing" >&2
  echo "MIGRAPHX_ROOT=$MIGRAPHX_ROOT" >&2
  echo "ROCM_ROOT=$ROCM_ROOT" >&2
  exit 2
fi
if [[ "$SKIP_ROCM_REFERENCE" != "1" ]]; then
  require_executable "$ROCM_KATAGO_BIN" "official ROCm KataGo binary"
fi

mkdir -p -- "$LOG_DIR" "$MIGRAPHX_CACHE_DIR" "$TMP_ROOT/tiny"

MGX_CONFIG="$TMP_ROOT/migraphx.cfg"
ROCM_CONFIG="$TMP_ROOT/rocm.cfg"
cat >"$MGX_CONFIG" <<EOF
numNNServerThreadsPerModel = 1
nnMaxBatchSize = $NN_BATCH_SIZE
migraphxUseFP16 = true
migraphxTransformerNHWC = true
migraphxProgramCache = true
migraphxBatchBuckets = false
# This suite intentionally exercises the raw, unguarded small-buffer FP16 path. Production
# configs should leave this false (or unset) until their exact platform and static shapes pass.
migraphxAllowFP16ForNon19x19 = true
homeDataDir = $MIGRAPHX_CACHE_DIR
EOF
cat >"$ROCM_CONFIG" <<EOF
numNNServerThreadsPerModel = 1
nnMaxBatchSize = $NN_BATCH_SIZE
rocmUseFP16 = true
rocmUseNHWC = true
EOF

export LD_LIBRARY_PATH="$MIGRAPHX_ROOT/lib:$MIGRAPHX_ROOT/lib/migraphx/lib:$ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MIGRAPHX_MLIR_USE_SPECIFIC_OPS
export MIGRAPHX_HOME_DATA_DIR="$MIGRAPHX_CACHE_DIR"
export MIGRAPHX_TRANSFORMER_NHWC=true
export MIGRAPHX_PROGRAM_CACHE=true
export MIGRAPHX_BATCH_BUCKETS=false
export KATAGO_TEST_NN_MAX_BATCH_SIZE="$NN_BATCH_SIZE"
export KATAGO_TEST_HOME_DATA_DIR="$MIGRAPHX_CACHE_DIR"

FAILURES=0
PASSES=0
XFAILS=0
SKIPS=0

run_gate() {
  local label="$1"
  shift
  local log="$LOG_DIR/$label.log"

  echo
  echo "===== RUN $label ====="
  "$@" 2>&1 | tee "$log"
  local status=${PIPESTATUS[0]}
  if [[ $status -eq 0 ]]; then
    echo "===== PASS $label ====="
    PASSES=$((PASSES + 1))
  else
    echo "===== FAIL $label (exit $status) =====" >&2
    FAILURES=$((FAILURES + 1))
  fi
}

run_layer_coverage_observation() {
  local label="02-nn-layer-coverage"
  local log="$LOG_DIR/$label.log"

  echo
  echo "===== RUN $label ====="
  "$KATAGO_BIN" runnnlayertests 2>&1 | tee "$log"
  local status=${PIPESTATUS[0]}
  if [[ $status -ne 0 ]]; then
    echo "===== FAIL $label (exit $status) =====" >&2
    FAILURES=$((FAILURES + 1))
  elif grep -Eq 'Tested [1-9][0-9]* configurations' "$log"; then
    echo "===== PASS $label ====="
    PASSES=$((PASSES + 1))
  else
    echo "===== SKIP $label: MIGraphX exposes no direct layer-test configurations ====="
    SKIPS=$((SKIPS + 1))
  fi
}

run_known_9x9_fp16_xfail() {
  local label="13-testgpuerror-9-fp16-known-xfail"
  local log="$LOG_DIR/$label.log"

  echo
  echo "===== RUN $label ====="
  "$KATAGO_BIN" testgpuerror \
    -config "$MGX_CONFIG" \
    -model "$KATAGO_MODEL" \
    -boardsize 9 \
    -quick 2>&1 | tee "$log"
  local status=${PIPESTATUS[0]}

  if [[ $status -eq 0 ]]; then
    echo "===== XPASS $label: the known issue may be fixed; review and update this baseline ====="
    PASSES=$((PASSES + 1))
  elif grep -q 'Computed stats on 652 positions' "$log" &&
       grep -Eq 'current cfg error vs reference winrateError:.*2\.00766%.*3\.06853%' "$log" &&
       grep -Eq 'batched fp32 error vs reference winrateError:.*0\.00000%.*0\.00000%' "$log"; then
    echo "===== XFAIL $label: known 9x9-buffer FP16 99% winrate gate failure ====="
    XFAILS=$((XFAILS + 1))
  else
    echo "===== FAIL $label: failure did not match the known baseline (exit $status) =====" >&2
    FAILURES=$((FAILURES + 1))
  fi
}

run_batch_shape_observation() {
  local label="$1"
  local board_size="$2"
  local log="$LOG_DIR/$label.log"

  echo
  echo "===== RUN $label ====="
  "$KATAGO_BIN" testgpuerror \
    -config "$MGX_CONFIG" \
    -model "$KATAGO_MODEL" \
    -boardsize "$board_size" \
    -quick \
    -override-config nnMaxBatchSize=1,migraphxAllowFP16ForNon19x19=true \
    2>&1 | tee "$log"
  local status=${PIPESTATUS[0]}

  if grep -q 'Computed stats on ' "$log"; then
    echo "===== OBSERVATION $label (exit $status; inspect the log before setting a gate) ====="
    SKIPS=$((SKIPS + 1))
  else
    echo "===== FAIL $label: no completed numerical statistics (exit $status) =====" >&2
    FAILURES=$((FAILURES + 1))
  fi
}

run_official_rocm_reference_generation() {
  local label="17-official-rocm-fp32-reference"
  local log="$LOG_DIR/$label.log"
  local reference_file="$TMP_ROOT/official-rocm-fp32-manyposes.txt"

  echo
  echo "===== RUN $label ====="
  "$ROCM_KATAGO_BIN" runnnonmanyposestest \
    "$KATAGO_MODEL" false false 0 false \
    >"$reference_file" 2>"$log"
  local status=$?
  cat "$log"
  if [[ $status -eq 0 && -s "$reference_file" ]]; then
    echo "===== PASS $label ====="
    PASSES=$((PASSES + 1))
  else
    echo "===== FAIL $label (exit $status) =====" >&2
    FAILURES=$((FAILURES + 1))
  fi
}

check_cross_backend_error_limits() {
  local label="18-migraphx-fp32-vs-official-rocm-fp32-limits"
  local input_log="$LOG_DIR/18-migraphx-fp32-vs-official-rocm-fp32.log"

  echo
  echo "===== RUN $label ====="
  if awk \
    -v win_max="$CROSS_WIN_SQUERR_MAX" \
    -v score_max="$CROSS_SCORE_SQUERR_MAX" \
    -v policy_max="$CROSS_POLICY_SQUERR_MAX" '
      $1 == "winProbSquerr" { win = $2; found_win = 1 }
      $1 == "scoreMeanSquerr" { score = $2; found_score = 1 }
      $1 == "policyProbSquerr" { policy = $2; found_policy = 1 }
      END {
        if (!found_win || !found_score || !found_policy)
          exit 2
        if (win > win_max || score > score_max || policy > policy_max)
          exit 1
      }
    ' "$input_log"; then
    echo "===== PASS $label ====="
    PASSES=$((PASSES + 1))
  else
    local status=$?
    echo "===== FAIL $label (limit check exit $status) =====" >&2
    FAILURES=$((FAILURES + 1))
  fi
}

echo "MIGraphX correctness regression"
echo "  KataGo:  $KATAGO_BIN"
echo "  Model:   $KATAGO_MODEL"
echo "  Model SHA-256: $(sha256sum "$KATAGO_MODEL" | awk '{print $1}')"
echo "  Batch:   $NN_BATCH_SIZE"
echo "  MLIR ops: $MIGRAPHX_MLIR_USE_SPECIFIC_OPS"
echo "  Logs:    $LOG_DIR"
echo "  Note: this suite is GPU-intensive and may take tens of minutes."

"$KATAGO_BIN" version >"$LOG_DIR/environment.log" 2>&1
if [[ "$SKIP_ROCM_REFERENCE" != "1" ]]; then
  "$ROCM_KATAGO_BIN" version >>"$LOG_DIR/environment.log" 2>&1
fi

run_gate "01-base-runtests" "$KATAGO_BIN" runtests
run_layer_coverage_observation
run_gate "03-tiny-nn" "$KATAGO_BIN" runtinynntests "$TMP_ROOT/tiny" 1.0

run_gate "04-batching-fixed10-fp16" \
  "$KATAGO_BIN" runnnbatchingtest "$KATAGO_MODEL" false false true
run_gate "05-batching-fixed10-fp32" \
  "$KATAGO_BIN" runnnbatchingtest "$KATAGO_MODEL" false false false

run_gate "06-backend-reference-fp16" \
  "$KATAGO_BIN" testbackendreference -config "$MGX_CONFIG" -model "$KATAGO_MODEL"
run_gate "07-canary-all-sym-fp16" \
  "$KATAGO_BIN" runnnevalcanarytests -config "$MGX_CONFIG" -model "$KATAGO_MODEL" -symmetry -1
run_gate "08-canary-all-sym-fp32" \
  "$KATAGO_BIN" runnnevalcanarytests -config "$MGX_CONFIG" -model "$KATAGO_MODEL" -symmetry -1 \
  -override-config migraphxUseFP16=false

run_gate "09-testgpuerror-19-quick" \
  "$KATAGO_BIN" testgpuerror -config "$MGX_CONFIG" -model "$KATAGO_MODEL" -boardsize 19 -quick \
  -override-config policyOptimism=0.25
run_gate "10-testgpuerror-rectangle-quick" \
  "$KATAGO_BIN" testgpuerror -config "$MGX_CONFIG" -model "$KATAGO_MODEL" -boardsize rectangle -quick \
  -override-config policyOptimism=0.25
run_gate "11-testgpuerror-13-quick" \
  "$KATAGO_BIN" testgpuerror -config "$MGX_CONFIG" -model "$KATAGO_MODEL" -boardsize 13 -quick
run_gate "12-testgpuerror-10x14-quick" \
  "$KATAGO_BIN" testgpuerror -config "$MGX_CONFIG" -model "$KATAGO_MODEL" -boardsize 10x14 -quick
run_gate "13-testgpuerror-9-fp32-only-quick" \
  "$KATAGO_BIN" testgpuerror -config "$MGX_CONFIG" -model "$KATAGO_MODEL" -boardsize 9 -quick \
  -override-config migraphxUseFP16=false

if [[ "$SKIP_KNOWN_XFAIL" == "1" ]]; then
  echo "SKIP known 9x9-buffer FP16 diagnostic (SKIP_KNOWN_XFAIL=1)"
  SKIPS=$((SKIPS + 1))
else
  run_known_9x9_fp16_xfail
fi

if [[ "$SKIP_BATCH_SHAPE_DIAGNOSTICS" == "1" ]]; then
  echo "SKIP true static-batch-1 small-buffer diagnostics (SKIP_BATCH_SHAPE_DIAGNOSTICS=1)"
  SKIPS=$((SKIPS + 2))
else
  run_batch_shape_observation "14-testgpuerror-9-fp16-static-batch1" 9
  run_batch_shape_observation "15-testgpuerror-13-fp16-static-batch1" 13
fi

if [[ "$SKIP_ROCM_REFERENCE" == "1" ]]; then
  echo "SKIP official ROCm comparisons (SKIP_ROCM_REFERENCE=1)"
  SKIPS=$((SKIPS + 3))
else
  run_gate "16-official-rocm-testgpuerror-9-quick" \
    "$ROCM_KATAGO_BIN" testgpuerror -config "$ROCM_CONFIG" -model "$KATAGO_MODEL" -boardsize 9 -quick

  run_official_rocm_reference_generation
  run_gate "18-migraphx-fp32-vs-official-rocm-fp32" \
    "$KATAGO_BIN" runnnonmanyposestest \
    "$KATAGO_MODEL" false false 0 false "$TMP_ROOT/official-rocm-fp32-manyposes.txt"
  check_cross_backend_error_limits
fi

echo
echo "===== SUMMARY ====="
echo "PASS:  $PASSES"
echo "XFAIL: $XFAILS"
echo "SKIP:  $SKIPS"
echo "FAIL:  $FAILURES"
echo "Logs:  $LOG_DIR"

if [[ $FAILURES -ne 0 ]]; then
  exit 1
fi
exit 0

