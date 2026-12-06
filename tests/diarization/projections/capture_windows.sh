#!/usr/bin/env bash
set -euo pipefail
if (( $# < 5 || $# % 2 == 0 )); then
  echo 'Usage: capture_windows.sh SDK GGUF OUTPUT_DIR RECORDING_ID WAV [RECORDING_ID WAV ...]' >&2
  exit 2
fi
sdk=$(realpath "$1")
model=$(realpath "$2")
mkdir -p "$3"
out=$(realpath "$3")
shift 3
root=$(cd "$(dirname "$0")/../../.." && pwd)
"${CXX:-g++}" -std=c++17 -O2 -shared -fPIC "$root/tests/diarization/native/capture_window.cpp" \
    -ldl -o "$out/hook.so"
while (( $# )); do
  name=$1
  wav=$2
  shift 2
  mkdir -p "$out/$name"
  SORTFORMER_FIXTURE_DIR="$out/$name" LD_PRELOAD="$out/hook.so" \
    "$sdk/bin/nemo-speech" diarize "$wav" --model "$model" --device cuda:0 --preset v3-offline \
    --format rttm --force -o "$out/$name/turns.rttm"
  for file in "$out/$name"/window-*.bin; do
    ln -sf "$file" "$out/$name-$(basename "$file")"
  done
done
