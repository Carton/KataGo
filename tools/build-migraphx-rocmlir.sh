#!/usr/bin/env bash
set -euo pipefail

# Build the released MIGraphX 2.16 stack with rocMLIR for the local TheRock
# ROCm 7.14 bundle. This is intentionally a source build: that bundle has LLVM
# MLIR but does not include rocMLIR::rockCompiler.
#
# Requires CMake, Ninja, Git, Python development headers, pybind11, SQLite,
# Boost, and msgpack-cxx. Optional dependency prefixes can be set below.
# Typical usage:
#   tools/build-migraphx-rocmlir.sh
#
# The script builds libraries and KataGo binaries only. It never starts a
# contribution client or server.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROCM_ROOT="${ROCM_ROOT:-$REPO_ROOT/../katago_1.18.1/rocm-gfx1151-7.14.0}"
MIGRAPHX_DEPS_PREFIX="${MIGRAPHX_DEPS_PREFIX-/tmp/katago-migraphx-deps/usr}"
KATAGO_PROTOBUF_ROOT="${KATAGO_PROTOBUF_ROOT:-}"
WORK_ROOT="${WORK_ROOT:-/tmp/katago-rocmlir-build}"
GPU_TARGETS="${GPU_TARGETS:-gfx1151}"
JOBS="${JOBS:-16}"
BUILD_KATAGO="${BUILD_KATAGO:-1}"

# MIGraphX 2.16 requires rocMLIR's C API version 5. The rolling 7.14 branch
# advanced to API 6 shortly after the MIGraphX release, hence this exact pin.
ROCMLIR_COMMIT="205a53fec255d1655e133bb4d0850535ee3127b1"
ROCMLIR_BRANCH="gpuep-releases/therock-7.14"
MIGRAPHX_TAG="rocm-7.14"

ROCMLIR_SRC="$WORK_ROOT/rocmlir-src"
ROCMLIR_BUILD="$WORK_ROOT/rocmlir-build"
ROCMLIR_INSTALL="$WORK_ROOT/rocmlir-install"
MIGRAPHX_SRC="$WORK_ROOT/migraphx-src"
MIGRAPHX_BUILD="$WORK_ROOT/migraphx-build"
MIGRAPHX_INSTALL="${MIGRAPHX_INSTALL:-/tmp/katago-migraphx-install-mlir}"

for command in cmake git ninja; do
  if ! command -v "$command" >/dev/null; then
    echo "Missing required command: $command" >&2
    exit 2
  fi
done
ROCM_LLVM_BIN="$ROCM_ROOT/llvm/bin"
if [[ ! -x "$ROCM_LLVM_BIN/clang" ]]; then
  ROCM_LLVM_BIN="$ROCM_ROOT/lib/llvm/bin"
fi
for required in "$ROCM_LLVM_BIN/clang" "$ROCM_LLVM_BIN/clang++"; do
  if [[ ! -e "$required" ]]; then
    echo "Required ROCm/dependency path not found: $required" >&2
    echo "Set ROCM_ROOT to the extracted ROCm SDK." >&2
    exit 2
  fi
done

MIGRAPHX_PREFIX_PATH="$ROCMLIR_INSTALL${MIGRAPHX_DEPS_PREFIX:+;$MIGRAPHX_DEPS_PREFIX};$ROCM_ROOT"

mkdir -p "$WORK_ROOT"
if [[ ! -d "$ROCMLIR_SRC/.git" ]]; then
  git clone --depth 1 --branch "$ROCMLIR_BRANCH" https://github.com/ROCm/rocMLIR.git "$ROCMLIR_SRC"
fi
if ! git -C "$ROCMLIR_SRC" cat-file -e "$ROCMLIR_COMMIT^{commit}" 2>/dev/null; then
  git -C "$ROCMLIR_SRC" fetch --depth 1 origin "$ROCMLIR_COMMIT"
fi
git -C "$ROCMLIR_SRC" checkout --detach "$ROCMLIR_COMMIT"

cmake -S "$ROCMLIR_SRC" -B "$ROCMLIR_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$ROCMLIR_INSTALL" \
  -DCMAKE_C_COMPILER="$ROCM_LLVM_BIN/clang" \
  -DCMAKE_CXX_COMPILER="$ROCM_LLVM_BIN/clang++" \
  -DROCM_PATH="$ROCM_ROOT" \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT" \
  -DLLVM_ENABLE_PROJECTS='mlir;lld' \
  -DLLVM_TARGETS_TO_BUILD=AMDGPU \
  -DLLVM_BUILD_TESTS=OFF \
  -DLLVM_BUILD_EXAMPLES=OFF \
  -DLLVM_BUILD_BENCHMARKS=OFF \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
  -DBUILD_FAT_LIBROCKCOMPILER=ON
cmake --build "$ROCMLIR_BUILD" --target librockCompiler -j "$JOBS"
# rocMLIR's unrestricted install target expects an optional translation library
# that is not built in this minimal configuration. The devel component contains
# the static library, headers and CMake package MIGraphX actually consumes.
cmake --install "$ROCMLIR_BUILD" --component devel

if [[ ! -d "$MIGRAPHX_SRC/.git" ]]; then
  git clone --depth 1 --branch "$MIGRAPHX_TAG" https://github.com/ROCm/AMDMIGraphX.git "$MIGRAPHX_SRC"
fi
if ! grep -q 'function(rocm_add_version_resource)' "$MIGRAPHX_SRC/CMakeLists.txt"; then
  git -C "$MIGRAPHX_SRC" apply "$REPO_ROOT/tools/patches/migraphx-rocm-7.14-linux-rocm-cmake.patch"
fi
FP32_ATTN_PATCH="$REPO_ROOT/tools/patches/migraphx-gfx11-fp32-attention-fallback.patch"
if ! git -C "$MIGRAPHX_SRC" apply --reverse --check "$FP32_ATTN_PATCH" >/dev/null 2>&1; then
  git -C "$MIGRAPHX_SRC" apply "$FP32_ATTN_PATCH"
fi

cmake -S "$MIGRAPHX_SRC" -B "$MIGRAPHX_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$MIGRAPHX_INSTALL" \
  -DCMAKE_C_COMPILER="$ROCM_LLVM_BIN/clang" \
  -DCMAKE_CXX_COMPILER="$ROCM_LLVM_BIN/clang++" \
  -DROCM_PATH="$ROCM_ROOT" \
  -DCMAKE_PREFIX_PATH="$MIGRAPHX_PREFIX_PATH" \
  -DGPU_TARGETS="$GPU_TARGETS" \
  -DMIGRAPHX_ENABLE_GPU=ON \
  -DMIGRAPHX_ENABLE_CPU=OFF \
  -DMIGRAPHX_ENABLE_PYTHON=OFF \
  -DMIGRAPHX_ENABLE_MLIR=ON \
  -DMIGRAPHX_USE_COMPOSABLEKERNEL=OFF \
  -DMIGRAPHX_USE_AMDMLSS=OFF
cmake --build "$MIGRAPHX_BUILD" --target migraphx_c migraphx_gpu migraphx-driver -j "$JOBS"
cmake --install "$MIGRAPHX_BUILD" --component runtime
cmake --install "$MIGRAPHX_BUILD" --component devel

echo "Built rocMLIR-enabled MIGraphX at: $MIGRAPHX_INSTALL"
if [[ "$BUILD_KATAGO" != 0 ]]; then
  for suffix in mlir mlir-distributed; do
    distributed=0
    if [[ "$suffix" == mlir-distributed ]]; then
      distributed=1
    fi
    build_dir="$REPO_ROOT/cpp/build-migraphx-$suffix"
    cmake -S "$REPO_ROOT/cpp" -B "$build_dir" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DUSE_BACKEND=MIGRAPHX \
      -DBUILD_DISTRIBUTED="$distributed" \
      -DROCM_PATH="$MIGRAPHX_INSTALL" \
      -DCMAKE_PREFIX_PATH="${KATAGO_PROTOBUF_ROOT:+$KATAGO_PROTOBUF_ROOT;}$MIGRAPHX_INSTALL;$ROCM_ROOT" \
      -DMIGRAPHX_INCLUDE_DIR="$MIGRAPHX_INSTALL/include" \
      -DMIGRAPHX_C_LIBRARY="$MIGRAPHX_INSTALL/lib/libmigraphx_c.so" \
      -DCMAKE_C_COMPILER=/usr/bin/gcc \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++
    cmake --build "$build_dir" -j "$JOBS"
  done
  echo "Distributed launcher: tools/run-migraphx-rocmlir-contribute-local.sh"
fi
