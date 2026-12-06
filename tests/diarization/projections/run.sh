#!/usr/bin/env bash
set -euo pipefail
if (( $# != 8 )); then
  echo 'Usage: run.sh SDK MODULE BUILD_DIR DIAR_GGUF ASR_WEIGHTS PCM CAPTURE_DIR OUTPUT_PREFIX' >&2
  exit 2
fi
sdk=$(realpath "$1")
module=$(realpath "$2")
out=$(realpath "$3")
model=$(realpath "$4")
weights=$(realpath "$5")
pcm=$(realpath "$6")
fixtures=$(realpath "$7")
prefix=$8
for order in forward reverse; do
  LD_PRELOAD=$("${CXX:-g++}" -print-file-name=libstdc++.so.6) \
     LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
     PROJECTION_Q8_MODULE="$module" "$out/bench" "$model" "$weights" "$pcm" "$fixtures" "$prefix.$order" "$order"
done
