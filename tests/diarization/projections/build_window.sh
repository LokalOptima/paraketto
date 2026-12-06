#!/usr/bin/env bash
set -euo pipefail
if (( $# != 1 )); then echo 'Usage: build_window.sh BUILD_DIR' >&2; exit 2; fi
mkdir -p "$1"
out=$(realpath "$1")/windows
cd "$(dirname "$0")/../../.."
make -s -f Makefile -f tests/diarization/projections/window.mk WINDOW_BENCH="$out" "$out"
