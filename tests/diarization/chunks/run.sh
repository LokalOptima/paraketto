#!/usr/bin/env bash
set -euo pipefail
if (( $# != 6 )); then
    echo "Usage: $0 NEMO_SDK WAV ASR_WEIGHTS DIAR_GGUF OUTPUT_CSV sweep|confirm|narrow|narrow-confirm|mel-ahead|mel-ahead-confirm|pace-WIDTH|gemm" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
sdk=$(realpath "$1")
out="$root/scratch/diarization"
make -j2 -C "$root" -f Makefile -f tests/diarization/chunks/bench.mk \
    "NEMO_SDK=$sdk" scratch/diarization/chunks/build/bench
module=""
if [[ -n "${PARAKETTO_Q8_MODULE:-}" ]]; then
    PARAKETTO_Q8_MODULE=$(realpath -e "$PARAKETTO_Q8_MODULE")
    export PARAKETTO_Q8_MODULE
    module=":$PARAKETTO_Q8_MODULE"
fi
cpp=$("${CXX:-g++}" -print-file-name=libstdc++.so.6)
export LD_LIBRARY_PATH="$out:$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$cpp:$out/hooks.so$module${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$out/chunks/build/bench" "$2" "$3" "$4" "$5" "$6"
