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
