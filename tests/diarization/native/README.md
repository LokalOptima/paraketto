# Native Sortformer window parity

The test captures the official CUDA backend's mel input, speaker-cache input, newly projected 512-channel embeddings and eight independent posteriors at 10 ms resolution. Capture uses the NeMo-Speech.cpp v0.3.1 C++ ABI on Linux. Model weights and recording stay local.

Build the engine objects with the project Makefile. Set `SDK` to the unpacked CUDA release, `MODEL` to the Nemotron 3 Diarization Q8_0 GGUF and `AUDIO` to a 16 kHz mono meeting WAV. From the repository root, run

```bash
out=scratch/diarization/native-oracle
mkdir -p "$out"
g++ -std=c++17 -O2 -shared -fPIC tests/diarization/native/capture_window.cpp -ldl -o "$out/capture_window.so"
make src/diarization/sortformer_window.o src/diarization/sortformer_gguf.o src/diarization/fp16_projection.o
cuda_home=${CUDA_HOME:-/usr/local/cuda}
g++ -std=c++17 -O3 -Isrc -I"$cuda_home/include" tests/diarization/native/window_parity.cpp \
    src/diarization/{sortformer_window,sortformer_gguf,fp16_projection}.o \
    -L"$cuda_home/lib64" -Wl,-rpath,"$cuda_home/lib64" -lcudart -o "$out/window_parity"
nvidia-smi
SORTFORMER_FIXTURE_DIR="$out" LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6):$PWD/$out/capture_window.so" \
    "$SDK/bin/nemo-speech" diarize "$AUDIO" --model "$MODEL" --device cuda:0 --preset v3-offline \
    -o "$out/reference.rttm" --format rttm --force
"$out/window_parity" "$MODEL" "$out"/window-*.bin
```

The capture selects windows 0, 1, 2 and 247 when present. Window 247 is the partial final window of the development meeting. Use a fresh output directory for each recording. The CSV's flip count compares individual speaker slots at probability 0.5. It does not measure turn-level or ground-truth accuracy.

On the validation RTX 5070 Ti, all 13 full-window fixtures had bit-identical cache embeddings, posterior mean absolute error at most 0.00000703, maximum absolute error 0.001109, and at most one speaker-slot flip per window. The acceptance limits are 0.00001 mean, 0.0015 maximum, and one flip per 16,000 slot decisions (at least one). Each shape's first eager result on a nonblocking stream must be bitwise equal to CUDA Graph replay.

## Native kernel comparisons

Isolated warm CUDA Graph times from the CUDA 12.9 benchmark build on the RTX 5070 Ti include all 31 layers, the input projection and the output head. Each A/B comparison used ABBA process order, five warm-up replays and nine groups of eight timed replays per shape. Each cell below averages the two run medians. [Raw measurements](../results/native-window-fusions.csv)

| Native Q8 path | First window | Steady window | Partial final window |
| --- | ---: | ---: | ---: |
| Separate attention products and softmax | 3.544 ms | 6.339 ms | 5.493 ms |
| Fused attention with SDK precision and split order | 3.393 ms | 5.656 ms | 4.972 ms |
| Fused attention, vectorized Q8 quantization and register-local split-K | 2.860 ms | 4.568 ms | 3.805 ms |

The fused attention reproduced SDK intermediate values through the final Transformer block on the first private fixture. The Q8 kernel change preserved all 365,376 previously validated native posteriors bit-for-bit across 13 private and held-out windows, including caller inputs offset by one float. On the steady 530-row window it removed the separate output-plane workspace (formerly reserved for four 2048-wide planes, 16.56 MiB) and all standalone split-K reductions.

The production CUDA 13.1 build generated different Q8 machine code. [Same-source compiler comparison](../joint/steady-timing.md)
