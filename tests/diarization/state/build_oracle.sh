#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then echo "Usage: $0 NEMO_SOURCE LLAMA_SOURCE OUTPUT.so" >&2; exit 2; fi
nemo=$(realpath "$1")
llama=$(realpath "$2")
out=$(realpath -m "$3")
cd "$(dirname "$0")/../../.."
cuda=${CUDA_HOME:-/usr/local/cuda}
arch=${ARCH:-sm_120}
mkdir -p "$(dirname "$out")"
"$cuda/bin/nvcc" -std=c++17 -O3 -Isrc -arch="$arch" -Xcompiler=-fPIC -c src/diarization/speaker_cache.cu -o "$out.o"
g++ -std=c++17 -O2 -shared -fPIC -Isrc -I"$cuda/include" -I"$nemo/src/asr/diar" -I"$nemo/src/asr" \
    -I"$nemo/src/common" -I"$nemo/src/asr/encoder" -I"$nemo/src/runtime/ggml" -I"$llama/ggml/include" \
    tests/diarization/state/meeting_oracle.cpp "$out.o" -L"$cuda/lib64" -lcudart -ldl -o "$out"
