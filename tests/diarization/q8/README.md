# Nemotron Q8 projections under concurrent ASR

The optional benchmark builds one CUDA translation unit from the NVIDIA v0.3.1 SDK sources and loads it alongside the shipped libraries. The rest of Nemotron and the high-priority, one-step CUTLASS Paraketto Ultra decoder use the same binaries. Each trial starts from the same resident, 16 kHz PCM and ends when word timestamps and speaker labels are ready.

## Full-meeting results

On the RTX 5070 Ti, in-register reduction plus four-value activation quantization cut unrestricted joint time from 3.695 s to 3.626 s in the first four-trial comparison. Fresh processes in reverse order gave 3.711 s and 3.634 s. Nemotron finished about 0.55 s before the transcript with the new kernels. We used that headroom to limit new diarizer windows during each of the 52 ASR decoding phases. Each table entry is a median of four unprofiled runs in the scheduling comparison.

| Configuration | Shipped, joint time | Tuned, joint time | Tuned, ASR ready | Tuned, Nemotron duration |
|---|---:|---:|---:|---:|
| ASR alone | 3.161 s | 3.158 s | 3.158 s | — |
| Unrestricted | 3.705 s | 3.619 s | 3.617 s | 3.110 s |
| Up to two new windows during each decoding phase | 3.865 s | **3.578 s** | 3.576 s | 3.505 s |
| Up to one new window during each decoding phase | 4.151 s | 3.791 s | 3.482 s | 3.790 s |

Two starts per decoding phase gave 3.589 s in the first scheduling experiment and 3.578 s in the final build. One start let ASR finish sooner but left the joint result waiting on Nemotron. The scheduling cap also slowed the shipped kernels. The measured setting is specific to this meeting, GPU and pair of models. All measured joint runs executed 248 Nemotron windows and reproduced all text, timestamp records, 1,380 turns and 11,659 word assignments. This comparison checks preservation of the released model's predictions.

In the initial four-trial screen, reserving less shared memory for short K splits took 3.743 s. Vectorizing only quantization took 3.718 s, vectorizing only the partial-sum reduction took 3.750 s, and combining those three took 3.747 s. In-register reduction alone took 3.641 s with the original 64-column tiles and 3.652 s with 32-column tiles. Recompiling the original implementation gave 3.698 s. All timings include time until the joined output is ready. The CSV identifies the initial quantizer's active-lane mask and the final build's explicit mask for each eight-lane group. [All 92 trials](../results/q8-projections.csv)

Nsight recorded 500 four-value quantizer launches, 500 Q8 matrix multiplies and zero separate split-K reduction launches in windows 86–89 of the tuned pipeline. The diarizer stream had 2,444 kernel launches across the four windows. The previous shipped-backend capture had 2,944, including 500 reductions. These are execution counts from instrumented runs.

## Kernel changes

The released matrix multiply uses 32-row, 64-column tiles. Its split-K heuristic considers the number of row tiles when choosing up to four thread blocks per dot product. The offline meeting also has multiple column tiles. Each split writes an FP32 partial to a separate plane in global memory and a second kernel reads and adds the planes.

- `stock` compiles the released translation unit unchanged as a control for the compiler and module loader.
- `one_stage` reserves one shared-memory buffer for shapes with a single 128-element K step. Longer products retain both buffers.
- `quant4` reads four adjacent activations per lane. Eight lanes compute the absolute maximum over the same 32 inputs and use the SDK scaling and rounding. Misaligned inputs take the original scalar path.
- `reduce4` combines four adjacent FP32 outputs per lane in the SDK's original plane order. `combined` enables all three changes above.
- `local_reduce` gives one block the full K dimension of an output tile. It computes the SDK's original partial sums, adds bias to the first partial and adds the partials in order in registers. It writes the result directly to the destination. `local_quant4` adds the four-value quantizer. `local32` tests the same in-register reduction with a narrower 32-column tile and the original quantizer.

A new process is required for each module because Nemotron captures kernel launches in CUDA Graphs. The benchmark checks the loaded projection symbol when a module path is supplied. Every timed run compares the transcript, timestamp JSON, ordered speaker turns and word speaker masks with its own serial reference. The four SHA-256 digests in the sidecar compare these same outputs with the shipped backend across processes. Hashes of numeric fields use the host byte order. The sidecar contains no transcript or raw speaker turns.

## Reproduction

Use an idle RTX 5070 Ti, the parent's pinned Linux CUDA SDK and model files, a CUDA 12.9 compiler and a patched checkout of the matching llama.cpp source. NVIDIA's SDK release pins llama.cpp at `bd4f514db14d87fded667787a7a963bfbaa98e89`. The build script checks the resulting Q8 source checksum. The following commands start in the Paraketto repository root. [SDK source and patch series](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/patches)

```sh
git clone --branch v0.3.1 --depth 1 https://github.com/NVIDIA/NeMo-Speech.cpp scratch/nemo-q8-src
git -C scratch/nemo-q8-src submodule update --init --depth 1 llama.cpp
(cd scratch/nemo-q8-src && scripts/llama-patches.sh edit)
ggml="$PWD/scratch/nemo-q8-src/.deps/llama.cpp-patches/ggml"
sdk=/path/to/nemo-sdk
wav=/path/to/meeting-16k.wav
asr=/path/to/paraketto-ultra-fp16.bin
diar=/path/to/nemotron.gguf
module="$PWD/scratch/diarization/q8/local_quant4.so"
uv run python tests/diarization/q8/build.py local_quant4 "$ggml" "$sdk" "$module"
tests/diarization/run.sh "$sdk" "$wav" "$asr" "$diar" /tmp/shipped.csv q8-schedule
PARAKETTO_Q8_MODULE="$module" tests/diarization/run.sh \
    "$sdk" "$wav" "$asr" "$diar" /tmp/tuned.csv q8-schedule
cmp /tmp/shipped.csv.sha256 /tmp/tuned.csv.sha256
```

The `q8` suite runs four warm repetitions with 256-second CPU lookahead and unrestricted GPU overlap. The `q8-schedule` suite interleaves standalone ASR, unrestricted joint inference and limits of one or two new Nemotron windows per ASR decoding phase. A window already on the GPU can finish. Starts during preprocessing and encoding are unrestricted, and ASR completion releases any waiting window. These settings apply to the development benchmark.

For a short Nsight capture, set `PARAKETTO_CAPTURE_FIRST=86` and use the parent's Nsight invocation with suite `q8`. The selected meeting must contain at least four windows from that index. The capture records the same 256-second lookahead configuration, runs a single trial, and writes per-window CSV timings. Use unprofiled trials to measure speed. [Parent benchmark](../README.md)

The upstream kernel and the context in the local patch are copyright 2026 NVIDIA Corporation & Affiliates. The local patch changes the CUDA launch geometry, quantization and split reduction. [Upstream license](../../../licenses/NVIDIA-NeMo-Speech.txt)
