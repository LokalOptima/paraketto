#!/usr/bin/env bash
# Run from the repository root. The prefix names the .nsys-rep, .sqlite, .csv and .json outputs.
set -euo pipefail
if (( $# != 10 )); then
    echo "usage: $0 INPUT.wav ASR_WEIGHTS DIAR_GGUF q8|fp16 WIDTH DEPTH AHEAD asr|diar|equal profile|profile-diar OUTPUT_PREFIX" >&2
    exit 2
fi
wav=$1
asr=$2
diar=$3
precision=$4
width=$5
depth=$6
ahead=$7
priority=$8
suite=$9
prefix=${10}
mkdir -p "$(dirname "$prefix")" scratch/diarization
make scratch/diarization/native-joint
(
    flock 9
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-event-trace=false \
        --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        --output="$prefix" scratch/diarization/native-joint "$wav" "$asr" "$diar" "$prefix.csv" \
        "$precision" "$suite" "$width" "$depth" "$ahead" "$priority"
) 9>scratch/diarization/gpu.lock
uv run python tests/diarization/joint/kernel_overlap.py "$prefix.sqlite" "$prefix.csv" "$precision" --out "$prefix.json"
