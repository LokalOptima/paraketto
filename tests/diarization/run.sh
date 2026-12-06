#!/usr/bin/env bash
set -euo pipefail

if (( $# < 5 || $# > 6 )); then
    echo "Usage: $0 NEMO_SDK WAV ASR_WEIGHTS DIAR_GGUF OUTPUT_CSV [matched|phases|graphs|windows|pipeline|capture|q8|q8-schedule]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
sdk=$(realpath "$1")
if [[ ! -f "$sdk/include/nemo_speech/diar.h" || ! -f "$sdk/lib/libnemo_speech_asr_c.so" ]]; then
    echo "Expected the extracted NeMo-Speech.cpp v0.3.1 Linux CUDA SDK at $sdk" >&2
    exit 2
fi
make -C "$root" "NEMO_SDK=$sdk" scratch/diarization/bench
out="$root/scratch/diarization"
# The SDK bundles an older libstdc++. The application and interposed C++
# functions share the host compiler's ABI and need its runtime loaded first.
host_cpp=$("${CXX:-g++}" -print-file-name=libstdc++.so.6)
module=""
if [[ -n "${PARAKETTO_Q8_MODULE:-}" ]]; then
    export PARAKETTO_Q8_MODULE
    PARAKETTO_Q8_MODULE=$(realpath -e "$PARAKETTO_Q8_MODULE")
    module=":$PARAKETTO_Q8_MODULE"
fi
export LD_PRELOAD="$host_cpp:$out/hooks.so$module${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$out/bench" "$2" "$3" "$4" "$5" "${6:-matched}"
