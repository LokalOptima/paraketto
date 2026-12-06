#!/usr/bin/env bash
set -euo pipefail
if (( $# < 6 )); then
  echo 'Usage: run_windows.sh BUILD_DIR GGUF ASR_WEIGHTS WAV PREFIX FIXTURE... ' >&2
  exit 2
fi
out=$1
model=$2
asr=$3
wav=$4
prefix=$5
shift 5
for order in forward reverse; do
  "$out/windows" "$model" "$asr" "$wav" "$prefix" "$order" "$@"
done
uv run python "$(dirname "$0")/summarize_window.py" "$prefix" "$prefix.json" "$@"
