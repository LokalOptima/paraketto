#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then echo 'Usage: build.sh PATCHED_GGML_DIR SDK_DIR BUILD_DIR' >&2; exit 2; fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
ggml=$(realpath "$1")
sdk=$(realpath "$2")
mkdir -p "$3"
out=$(realpath "$3")
src="$root/tests/diarization/projections"
arch=${ARCH:-sm_120}
sdk_cuda=${SDK_CUDA_HOME:-/usr/local/cuda-12.9}
cuda=${CUDA_HOME:-/usr/local/cuda}
"$sdk_cuda/bin/nvcc" -std=c++17 -O3 -arch="$arch" -DGGML_CUDA_USE_GRAPHS -Xcompiler=-fPIC -shared \
    --cudart shared -I"$ggml/include" -I"$ggml/src" -I"$ggml/src/ggml-cuda" \
    "$src/sdk.cu" -L"$sdk/lib" -lggml-cuda -lggml-base -o "$out/projection-sdk.so"
"$cuda/bin/nvcc" -std=c++17 -O3 -arch="$arch" --cudart shared --expt-relaxed-constexpr -I"$root/third_party/cutlass/include" -c "$src/casts.cu" -o "$out/casts.o"
make -s -C "$root" ARCH="$arch" src/chunk_decoder.o src/weights.o src/cutlass_gemm.o src/kernels.o src/audio_resample.o src/audio_resample_cuda.o
"${CXX:-g++}" -std=c++17 -O3 -march=native -Wno-deprecated-declarations -I"$root/src" -I"$root/third_party" \
    -I"$cuda/include" -I"$ggml/include" "$src/bench.cpp" "$root/src/conformer.cpp" "$out/casts.o" \
    "$root/src/chunk_decoder.o" "$root/src/weights.o" "$root/src/cutlass_gemm.o" "$root/src/kernels.o" \
    "$root/src/audio_resample.o" "$root/src/audio_resample_cuda.o" \
    -L"$out" -Wl,-rpath,'$ORIGIN' -l:projection-sdk.so \
    -L"$sdk/lib" -Wl,-rpath-link,"$sdk/lib" -lggml-cuda -lggml-base \
    -L"$cuda/lib64" -lcudart -pthread -ldl $(pkg-config --libs libswresample libavutil) -o "$out/bench"
