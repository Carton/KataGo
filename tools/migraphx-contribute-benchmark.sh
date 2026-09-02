#!/usr/bin/env bash
set -euo pipefail

# Approximate the workload of the distributed self-play client without contacting the
# contribution server. The default values match the currently paused client:
# 20 concurrent games, the current b11 transformer model, FP16, and a 19x19 board.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COMPARE_ROOT="${KATAGO_COMPARE_ROOT:-$REPO_ROOT/../katago_1.18.1}"

KATAGO_BIN="${KATAGO_BIN:-$REPO_ROOT/cpp/build-migraphx-native/katago}"
MODEL_FILE="${MODEL_FILE:-$COMPARE_ROOT/contrib/kata1/models/kata1-tf3-b11c768-s11001M-d5973M.bin.gz}"
CONFIG_FILE="${CONFIG_FILE:-$REPO_ROOT/cpp/configs/task_example.cfg}"
MIGRAPHX_ROOT="${KATAGO_MIGRAPHX_ROOT:-/home/user/tmp/katago-migraphx-install-mlir}"
ROCM_ROOT="${KATAGO_ROCM_ROOT:-$COMPARE_ROOT/rocm-gfx1151-7.14.0}"

THREADS="${THREADS:-20}"
VISITS="${VISITS:-1000}"
POSITIONS="${POSITIONS:-10}"
BOARD_SIZE="${BOARD_SIZE:-19}"
GAME_TIME="${GAME_TIME:-5}"
NN_MAX_BATCH_SIZE="${NN_MAX_BATCH_SIZE:-10}"
REFERENCE_NN_EVALS_PER_SEC="${REFERENCE_NN_EVALS_PER_SEC:-346.29}"
TRANSFORMER_NHWC="${MIGRAPHX_TRANSFORMER_NHWC:-true}"
MIGRAPHX_BATCH_BUCKETS="${MIGRAPHX_BATCH_BUCKETS:-false}"
MIGRAPHX_HOME_DATA_DIR="${MIGRAPHX_HOME_DATA_DIR:-}"
MIGRAPHX_MLIR_USE_SPECIFIC_OPS="${MIGRAPHX_MLIR_USE_SPECIFIC_OPS:-}"

for required_file in "$KATAGO_BIN" "$MODEL_FILE" "$CONFIG_FILE"; do
  if [[ ! -e "$required_file" ]]; then
    echo "Required file not found: $required_file" >&2
    exit 2
  fi
done

if [[ ! -d "$MIGRAPHX_ROOT/lib" || ! -d "$ROCM_ROOT/lib" ]]; then
  echo "MIGraphX or ROCm library directory not found." >&2
  echo "  MIGRAPHX_ROOT=$MIGRAPHX_ROOT" >&2
  echo "  ROCM_ROOT=$ROCM_ROOT" >&2
  exit 2
fi

export LD_LIBRARY_PATH="$MIGRAPHX_ROOT/lib:$MIGRAPHX_ROOT/lib/migraphx/lib:$ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MIGRAPHX_MLIR_USE_SPECIFIC_OPS

OVERRIDE_CONFIG="numSearchThreads=$THREADS,nnMaxBatchSize=$NN_MAX_BATCH_SIZE,requireMaxBoardSize=false,migraphxUseFP16=true,migraphxTransformerNHWC=$TRANSFORMER_NHWC,migraphxProgramCache=true,migraphxBatchBuckets=$MIGRAPHX_BATCH_BUCKETS"
if [[ -n "$MIGRAPHX_HOME_DATA_DIR" ]]; then
  OVERRIDE_CONFIG+=",homeDataDir=$MIGRAPHX_HOME_DATA_DIR"
fi
# Extra comma-separated config overrides for A/B experiments, e.g.
# EXTRA_OVERRIDE_CONFIG=migraphxFP16QuantizeOps=convolution,dot
if [[ -n "${EXTRA_OVERRIDE_CONFIG:-}" ]]; then
  OVERRIDE_CONFIG+=",$EXTRA_OVERRIDE_CONFIG"
fi

if [[ -n "${BENCHMARK_LOG:-}" ]]; then
  LOG_FILE="$BENCHMARK_LOG"
  KEEP_LOG=true
else
  LOG_FILE="$(mktemp "${TMPDIR:-/tmp}/katago-migraphx-benchmark.XXXXXX.log")"
  KEEP_LOG=false
fi

cleanup() {
  if [[ "$KEEP_LOG" == false ]]; then
    rm -f -- "$LOG_FILE"
  fi
}
trap cleanup EXIT

echo "Running MIGraphX benchmark workload (not contribute):"
echo "  model       = $MODEL_FILE"
echo "  threads     = $THREADS"
echo "  board       = ${BOARD_SIZE}x${BOARD_SIZE}"
echo "  visits      = $VISITS"
echo "  positions   = $POSITIONS"
echo "  max batch   = $NN_MAX_BATCH_SIZE"
echo "  buckets     = $MIGRAPHX_BATCH_BUCKETS"
echo "  transformer = $TRANSFORMER_NHWC"
echo "  mlir ops    = ${MIGRAPHX_MLIR_USE_SPECIFIC_OPS:-default}"
echo "  home data   = ${MIGRAPHX_HOME_DATA_DIR:-default}"
echo "  reference   = $REFERENCE_NN_EVALS_PER_SEC nn evals/sec"
echo

"$KATAGO_BIN" benchmark \
  -config "$CONFIG_FILE" \
  -model "$MODEL_FILE" \
  -threads "$THREADS" \
  -visits "$VISITS" \
  -fixed-batch-size "$NN_MAX_BATCH_SIZE" \
  -numpositions "$POSITIONS" \
  -boardsize "$BOARD_SIZE" \
  -time "$GAME_TIME" \
  -no-server-thread-test \
  -no-half-batch-size-test \
  -override-config "$OVERRIDE_CONFIG" \
  2>&1 | tee "$LOG_FILE"

actual_nnevals="$(tr '\r' '\n' < "$LOG_FILE" | awk '
  /nnEvals\/s =/ {
    for(i = 1; i <= NF; i++) {
      if($i == "=" && $(i - 1) == "nnEvals/s")
        value = $(i + 1)
    }
  }
  END { if(value != "") print value }
')"

if [[ -n "$actual_nnevals" ]]; then
  awk -v actual="$actual_nnevals" -v reference="$REFERENCE_NN_EVALS_PER_SEC" \
    'BEGIN { printf "\nMIGraphX result: %s nn evals/sec\nCompared with contribute reference: %+.1f%%\n", actual, 100.0 * (actual / reference - 1.0) }'
else
  echo
  echo "Could not parse nnEvals/sec from benchmark output; see $LOG_FILE" >&2
fi

if [[ "$KEEP_LOG" == true ]]; then
  echo "Benchmark log: $LOG_FILE"
fi
