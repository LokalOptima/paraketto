#!/usr/bin/env bash
set -euo pipefail
if (( $# != 1 )); then echo 'Usage: build_window.sh BUILD_DIR' >&2; exit 2; fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$1"
out=$(realpath "$1")
cd "$root"
cuda=${CUDA_HOME:-/usr/local/cuda}
arch=${ARCH:-sm_120}
flags=(-std=c++17 -O3 -Isrc -arch="$arch" --expt-relaxed-constexpr)
"$cuda/bin/nvcc" "${flags[@]}" -c src/diarization/sortformer_window.cu -o "$out/window.o"
"$cuda/bin/nvcc" "${flags[@]}" -Ithird_party/cutlass/include -c src/diarization/fp16_projection.cu -o "$out/fp16_projection.o"
make -s ARCH="$arch" src/chunk_decoder.o src/weights.o src/cutlass_gemm.o src/kernels.o src/audio_resample.o src/audio_resample_cuda.o
"${CXX:-g++}" -std=c++17 -O3 -march=native -Wno-deprecated-declarations -Isrc -Ithird_party \
  -I"$cuda/include" tests/diarization/projections/window.cpp src/conformer.cpp src/diarization/sortformer_gguf.cpp \
  "$out/window.o" "$out/fp16_projection.o" src/chunk_decoder.o src/weights.o src/kernels.o src/cutlass_gemm.o \
  src/audio_resample.o src/audio_resample_cuda.o -L"$cuda/lib64" -lcudart -pthread -ldl \
  $(pkg-config --libs libswresample libavutil) -o "$out/windows"
