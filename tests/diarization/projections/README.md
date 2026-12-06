# Sortformer projection replay alongside the Paraketto encoder

On the RTX 5070 Ti, the engine’s existing CUTLASS FP16 projection reduced both the projection time and the time to finish both workloads. The table covers the 124 transformer projections in a Nemotron v3-offline window, using the SDK’s actual input to every projection. Each shared trial ran eight complete sweeps of the 124 matrices and one high-priority Paraketto Ultra encoder pass on 100 seconds of meeting audio. Times are medians across the two counterbalanced runs.

| Rows | Projection backend | Solo ms/sweep | Shared ms/sweep | Shared ASR ms | Joint ms for 8 sweeps + 1 encoder | Relative RMS difference from SDK |
|---:|---|---:|---:|---:|---:|---:|
| 265 | Tuned Q8 | 2.057 | 5.800 | 37.66 | 46.57 | 0 |
| 265 | CUTLASS FP16 accumulation | 1.468 | 5.360 | 36.37 | 43.02 | 0.360% |
| 265 | CUTLASS FP32 accumulation | 1.858 | 5.664 | 36.35 | 45.45 | 0.351% |
| 530 | Tuned Q8 | 3.136 | 6.981 | 38.22 | 56.01 | 0 |
| 530 | CUTLASS FP16 accumulation | 2.631 | 6.532 | 36.75 | 52.40 | 0.383% |
| 530 | CUTLASS FP32 accumulation | 3.226 | 7.094 | 36.70 | 56.92 | 0.375% |

The encoder alone took 35.24–35.27 ms during these trials. Both CUTLASS modes use FP16 inputs, weights and matrix output. They keep each learned projection bias in FP32. Expanding the 124 Q8_0 weight matrices already on device took 0.84 and 0.95 ms in the two runs. Keeping the expanded weights increases persistent device storage for those matrices from 98.81 to 186.00 MiB, a difference of 87.19 MiB. The conversion timing excludes model reads, transfers and allocations.

## What the replay measures

The capture adapter intercepts each `ggml_cuda_mul_mat_skinny_q8` or bias variant in the running NVIDIA SDK and forwards the call to the tuned Q8 module. It saves the first actual FP32 activation and a digest of the FP32 output for each of the four matrix shapes across all 31 layers, at both row counts. The replay reads all 124 trained matrices directly from the recording’s GGUF and requires that every Q8 result reproduce its SDK digest. Both execution orders passed all 248 checks. Each graph also ran once with the high-priority encoder active and reproduced every output digest for its own arithmetic. Every concurrent encoder pass reproduced its standalone encoder output byte for byte.

The graph includes activation conversion or quantization and bias application. It runs each projection against its own unmodified captured input. Drift cannot propagate to the next layer in this experiment. Full-window posteriors, cache updates, final speaker turns and end-to-end meeting latency require a separate evaluation. For FP16 accumulation, the largest single-element absolute difference was 2.123 at 265 rows and 2.019 at 530. The table’s RMS divides the aggregate norm of the error by the norm of the corresponding SDK values.

## Reproduction

Use CUDA 12.9 for the SDK adapter, the engine CUDA toolchain and its CUTLASS submodule, the v0.3.1 SDK binaries and matching patched ggml source. Build the `local_quant4` Q8 module with the [Q8 build instructions](../q8/README.md). Run from the repository root with `ggml`, `sdk`, `module`, `diar`, `asr`, and `wav` from those instructions. The WAV must contain at least 100 seconds of 16 kHz mono PCM16. The capture uses the first 48 seconds. The output directory for captures must initially be empty. Captures contain recording-derived activations and belong under `scratch/`.

```sh
exp=tests/diarization/projections
out=scratch/diarization/projections
mkdir -p "$out"
"$exp/build.sh" "$ggml" "$sdk" "$out"
(
  flock 9
  nvidia-smi
  python3 "$exp/capture.py" "$sdk" "$module" "$out/projection-sdk.so" "$wav" "$diar" "$out/activations"
) 9>scratch/diarization/gpu.lock
(
  flock 9
  nvidia-smi
  "$exp/run.sh" "$sdk" "$module" "$out" "$diar" "$asr" "$wav" "$out/activations" "$out/measure"
) 9>scratch/diarization/gpu.lock
python3 "$exp/summarize.py" "$out/measure" "$out/results.json"
```

The CSV files record four trials per case for each of two fresh processes. The JSON reports each process separately, including the fraction of the projection interval overlapping the encoder. It includes all four matrix families and the combined sweep. This covers one GPU, model, input and pair of window sizes. The captured 530-row sweep represents the first such window encountered in this recording.
