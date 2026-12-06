#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then echo "Usage: $0 NEMO_SOURCE LLAMA_SOURCE" >&2; exit 2; fi
nemo=$(realpath "$1")
llama=$(realpath "$2")
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
build=scratch/diarization/state
mkdir -p "$build"
cuda=${CUDA_HOME:-/usr/local/cuda}
arch=${ARCH:-sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')}
"$cuda/bin/nvcc" -std=c++17 -O3 -Isrc -arch="$arch" -c src/diarization/speaker_cache.cu -o "$build/state.o"
g++ -std=c++17 -O2 -Isrc -I"$cuda/include" -I"$nemo/src/common" -I"$nemo/src/asr/diar" -I"$nemo/src/asr" \
    -I"$nemo/src/asr/encoder" -I"$nemo/src/runtime/ggml" -I"$llama/ggml/include" \
    tests/diarization/state/test_cache.cpp "$nemo/src/asr/diar/aosc_state.cpp" "$build/state.o" \
    -L"$cuda/lib64" -lcudart -o "$build/test_cache"
"$build/test_cache"
