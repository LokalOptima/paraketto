#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: $0 SDK_DIRECTORY NEMO_SPEECH_SOURCE LLAMA_CPP_SOURCE BUILD_DIRECTORY" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
sdk=$(realpath "$1")
nemo=$(realpath "$2")
llama=$(realpath "$3")
mkdir -p "$4"
out=$(realpath "$4")
cuda=${CUDA_PATH:-/usr/local/cuda}
arch=${ARCH:-sm_120}
"$cuda/bin/nvcc" -std=c++17 -O3 -arch="$arch" -I"$root/src" -c \
    "$root/src/diarization/frontend.cu" -o "$out/frontend.o"
"$cuda/bin/nvcc" -std=c++17 -O3 -arch="$arch" -I"$root/src" -c \
    "$root/src/kernels.cu" -o "$out/asr-kernels.o"
"${CXX:-g++}" -std=c++17 -O3 -I"$root/src" -I"$cuda/include" -I"$sdk/include" \
    -I"$nemo/src/common" -I"$nemo/src/asr/features" -I"$nemo/src/asr" -I"$llama/ggml/include" \
    "$root/tests/diarization/frontend/test.cpp" "$out/frontend.o" "$out/asr-kernels.o" \
    -Wl,--export-dynamic -L"$sdk/lib" -Wl,-rpath-link,"$sdk/lib" -L"$cuda/lib64" \
    -lnemo_speech_asr_c -lnemo_speech_asr -lggml-base -lcudart -ldl -lpthread -o "$out/test_frontend"
