#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then echo 'Usage: build_steady.sh CUDA_TOOLKIT BUILD_DIR' >&2; exit 2; fi
cuda=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
cd "$(dirname "$0")/../../.."
arch=${ARCH:-sm_120}
flags=(-std=c++17 -O3 -Isrc -I"$cuda/include" --expt-relaxed-constexpr -arch="$arch")
"$cuda/bin/nvcc" "${flags[@]}" -Xptxas=-v -c src/diarization/sortformer_window.cu -o "$out/model.o" 2>"$out/model-ptxas.log"
"$cuda/bin/nvcc" "${flags[@]}" -Ithird_party/cutlass/include -c src/diarization/fp16_projection.cu -o "$out/projections.o"
"${CXX:-g++}" -std=c++17 -O3 -Wno-deprecated-declarations -Isrc -I"$cuda/include" \
    tests/diarization/projections/steady.cpp src/diarization/sortformer_gguf.cpp "$out/model.o" "$out/projections.o" \
    -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart -o "$out/steady"
"$cuda/bin/nvcc" --version >"$out/compiler.txt"
