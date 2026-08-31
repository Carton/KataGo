#!/usr/bin/env bash
set -euo pipefail

# Fast, repeatable raw-NN comparison between this tree's MIGraphX build and the
# official KataGo ROCm AppImage. No contribution server is contacted.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COMPARE_ROOT="${KATAGO_COMPARE_ROOT:-$REPO_ROOT/../katago_1.18.1}"
MIGRAPHX_BIN="${MIGRAPHX_BIN:-$REPO_ROOT/cpp/build-migraphx/katago}"
ROCM_RUNNER="${ROCM_RUNNER:-$COMPARE_ROOT/run-katago-rocm.sh}"
MODEL_FILE="${MODEL_FILE:-$COMPARE_ROOT/contrib/kata1/models/kata1-tf3-b11c768-s11001M-d5973M.bin.gz}"
CONFIG_FILE="${CONFIG_FILE:-$REPO_ROOT/cpp/configs/gtp_example.cfg}"
MIGRAPHX_ROOT="${KATAGO_MIGRAPHX_ROOT:-/tmp/katago-migraphx-install-legacy}"
ROCM_ROOT="${KATAGO_ROCM_ROOT:-$COMPARE_ROOT/rocm-gfx1151-7.14.0}"

# Defaults deliberately finish quickly. Each run already reports the median of ITERATIONS
# forwards, and REPEATS catches run-to-run drift. Increase REPEATS to 3 for publication-quality
# numbers, or BATCHES="1 4 8 10 16 20" for a full curve.
BATCHES="${BATCHES:-10 20}"
REPEATS="${REPEATS:-2}"
WARMUP="${WARMUP:-3}"
ITERATIONS="${ITERATIONS:-15}"
NN_THREADS="${NN_THREADS:-1}"
BOARD_SIZE="${BOARD_SIZE:-19}"
MIGRAPHX_TRANSFORMER_NHWC="${MIGRAPHX_TRANSFORMER_NHWC:-true}"
BACKENDS="${BACKENDS:-rocm migraphx}"
RESULT_DIR="${RESULT_DIR:-$REPO_ROOT/benchmark-results/$(date +%Y%m%d-%H%M%S)}"

for required in "$MIGRAPHX_BIN" "$ROCM_RUNNER" "$MODEL_FILE" "$CONFIG_FILE"; do
  if [[ ! -e "$required" ]]; then
    echo "Required file not found: $required" >&2
    exit 2
  fi
done
if [[ ! -d "$MIGRAPHX_ROOT/lib" || ! -d "$ROCM_ROOT/lib" ]]; then
  echo "MIGraphX or ROCm runtime directory not found." >&2
  exit 2
fi
mkdir -p -- "$RESULT_DIR"
TABLE="$RESULT_DIR/results.tsv"
printf 'backend\tbatch\trepeat\tthreads\trate_nn_s\twall_seconds\tusing_fp16\trevision\n' > "$TABLE"

MODEL_SHA256="$(sha256sum "$MODEL_FILE" | awk '{print $1}')"
{
  echo "model=$MODEL_FILE"
  echo "model_sha256=$MODEL_SHA256"
  echo "board_size=$BOARD_SIZE"
  echo "batches=$BATCHES"
  echo "repeats=$REPEATS"
  echo "warmup=$WARMUP"
  echo "iterations=$ITERATIONS"
  echo "nn_threads=$NN_THREADS"
  echo "migraphx_transformer_nhwc=$MIGRAPHX_TRANSFORMER_NHWC"
  echo "backends=$BACKENDS"
  echo "started_at=$(date --iso-8601=seconds)"
} > "$RESULT_DIR/metadata.txt"

run_one() {
  local backend="$1"
  local batch="$2"
  local repeat="$3"
  local stdout_file="$RESULT_DIR/${backend}-bs${batch}-run${repeat}.json"
  local stderr_file="$RESULT_DIR/${backend}-bs${batch}-run${repeat}.log"

  echo "[$backend] batch=$batch repeat=$repeat/$REPEATS"
  if [[ "$backend" == migraphx ]]; then
    env \
      LD_LIBRARY_PATH="$MIGRAPHX_ROOT/lib:$MIGRAPHX_ROOT/lib/migraphx/lib:$ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}" \
      "$MIGRAPHX_BIN" benchmarknn \
        -model "$MODEL_FILE" -config "$CONFIG_FILE" \
        -batch-size "$batch" -warmup "$WARMUP" -iterations "$ITERATIONS" \
        -boardsize "$BOARD_SIZE" -json \
        -override-config "numNNServerThreadsPerModel=$NN_THREADS,migraphxUseFP16=true,migraphxTransformerNHWC=$MIGRAPHX_TRANSFORMER_NHWC,migraphxProgramCache=true,migraphxBatchBuckets=true" \
        > "$stdout_file" 2> "$stderr_file"
  else
    "$ROCM_RUNNER" benchmarknn \
      -model "$MODEL_FILE" -config "$CONFIG_FILE" \
      -batch-size "$batch" -warmup "$WARMUP" -iterations "$ITERATIONS" \
      -boardsize "$BOARD_SIZE" -json \
      -override-config "numNNServerThreadsPerModel=$NN_THREADS,rocmUseFP16=true,rocmUseNHWC=true" \
      > "$stdout_file" 2> "$stderr_file"
  fi

  local json rate wall fp16 revision
  json="$(tail -n 1 "$stdout_file")"
  rate="$(sed -n 's/.*"actualWallNNEvalsPerSec":\([^,}]*\).*/\1/p' <<< "$json")"
  wall="$(sed -n 's/.*"actualWallSeconds":\([^,}]*\).*/\1/p' <<< "$json")"
  fp16="$(sed -n 's/.*"usingFP16":\([^,}]*\).*/\1/p' <<< "$json")"
  revision="$(sed -n 's/.*"revision":"\([^"]*\)".*/\1/p' <<< "$json")"
  if [[ -z "$rate" || -z "$wall" ]]; then
    echo "Could not parse benchmark JSON: $stdout_file" >&2
    exit 1
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$backend" "$batch" "$repeat" "$NN_THREADS" "$rate" "$wall" "$fp16" "$revision" >> "$TABLE"
}

# Interleave backends and batches to reduce thermal/order bias.
for ((repeat = 1; repeat <= REPEATS; repeat++)); do
  for batch in $BATCHES; do
    for backend in $BACKENDS; do
      run_one "$backend" "$batch" "$repeat"
    done
  done
done

echo
printf '%-8s %7s %12s %12s %12s\n' backend batch mean_nn_s min_nn_s max_nn_s
for batch in $BATCHES; do
  for backend in $BACKENDS; do
    awk -F '\t' -v backend="$backend" -v batch="$batch" '
      NR > 1 && $1 == backend && $2 == batch {
        value = $5 + 0.0
        sum += value; count++
        if(count == 1 || value < min) min = value
        if(count == 1 || value > max) max = value
      }
      END { if(count > 0) printf "%-8s %7d %12.2f %12.2f %12.2f\n", backend, batch, sum/count, min, max }
    ' "$TABLE"
  done
done

if [[ " $BACKENDS " == *" rocm "* && " $BACKENDS " == *" migraphx "* ]]; then
  echo
  printf '%-7s %14s %14s %14s\n' batch rocm_nn_s migraphx_nn_s mgx_vs_rocm
  for batch in $BATCHES; do
    awk -F '\t' -v batch="$batch" '
      NR > 1 && $2 == batch { sum[$1] += $5; count[$1]++ }
      END {
        rocm = sum["rocm"] / count["rocm"]
        mgx = sum["migraphx"] / count["migraphx"]
        printf "%-7d %14.2f %14.2f %13.1f%%\n", batch, rocm, mgx, 100.0 * mgx / rocm
      }
    ' "$TABLE"
  done
fi

echo
echo "Results: $RESULT_DIR"
