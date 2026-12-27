#!/usr/bin/env bash
# Build the Strata 0.1.96 ncx runtime for a mixed sm_60 + sm_75 pair.
#
# Tested with CUDA 12.6 (the CUDA 13 toolchain cannot build for sm_60).
# The result is: $BUILD_DIR/nemochonk/ncx
set -euo pipefail

STRATA_REPO="${STRATA_REPO:-https://github.com/Niko1221/Strata.git}"
STRATA_REF="${STRATA_REF:-3cc82e5}"          # v0.2.44 / engine 0.1.96
SRC_DIR="${SRC_DIR:-$PWD/Strata}"
BUILD_DIR="${BUILD_DIR:-$PWD/build-sm60-sm75}"
ARCHS="${ARCHS:-60;75}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
JOBS="${JOBS:-$(nproc)}"

for tool in git cmake; do
    command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "nvcc not found under CUDA_HOME=$CUDA_HOME" >&2; exit 1; }

if [ ! -d "$SRC_DIR/.git" ]; then
    git clone --filter=blob:none --no-checkout --depth 200 "$STRATA_REPO" "$SRC_DIR"
    git -C "$SRC_DIR" sparse-checkout init --cone
    git -C "$SRC_DIR" sparse-checkout set engine
fi
git -C "$SRC_DIR" rev-parse --verify "$STRATA_REF^{commit}" >/dev/null 2>&1 \
    || git -C "$SRC_DIR" fetch --depth 200 origin "$STRATA_REF"
git -C "$SRC_DIR" checkout "$STRATA_REF"

cmake -S "$SRC_DIR/engine" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_BUILD_NEMOCHONK=ON \
    -DSTRATA_EXPERIMENTAL_SM60=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DSTRATA_BUILD_TESTS=OFF

cmake --build "$BUILD_DIR" --target ncx -j "$JOBS"

echo
echo "Built: $BUILD_DIR/nemochonk/ncx"
"$BUILD_DIR/nemochonk/ncx" --version 2>&1 | head -1 || true
