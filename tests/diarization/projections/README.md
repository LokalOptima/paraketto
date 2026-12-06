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

The encoder alone took 35.24–35.27 ms during these trials. Both CUTLASS modes use FP16 inputs, weights and matrix output. They keep each learned projection bias in FP32. The supplemental FP32-accumulator kernel uses the same tile shape with row-major output, whereas the engine’s FP16 kernel writes the transposed column-major view. The control therefore varies operand layout as well as accumulation precision. Expanding the 124 Q8_0 weight matrices already on device took 0.84 and 0.95 ms in the two runs. Keeping the expanded weights increases persistent device storage for those matrices from 98.81 to 186.00 MiB, a difference of 87.19 MiB. The conversion timing excludes model reads, transfers and allocations.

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
  uv run python "$exp/capture.py" "$sdk" "$module" "$out/projection-sdk.so" "$wav" "$diar" "$out/activations"
) 9>scratch/diarization/gpu.lock
(
  flock 9
  nvidia-smi
  "$exp/run.sh" "$sdk" "$module" "$out" "$diar" "$asr" "$wav" "$out/activations" "$out/measure"
) 9>scratch/diarization/gpu.lock
uv run python "$exp/summarize.py" "$out/measure" "$out/results.json"
```

The CSV files record four trials per case for each of two fresh processes. The JSON reports each process separately, including the fraction of the projection interval overlapping the encoder. It includes all four matrix families and the combined sweep. This covers one GPU, model, input and pair of window sizes. The captured 530-row sweep represents the first such window encountered in this recording.

## Native full-window comparison

`SortformerWindow` accepts `SortformerProjection::cutlass_fp16` for the four projections in every transformer layer. The stack and speaker projection retain Q8, so the two variants use identical stacked embeddings. Inputs are the exact mel and cache tensors captured from the released SDK. Within a window, the candidate’s own outputs feed every subsequent layer. Each measured trial replays a complete captured window four times on one stream and optionally runs one unchanged Paraketto Ultra encoder pass on another. An untimed eager pass supplies the per-backend reference for byte-level checks after every graph trial. The native test needs no SDK libraries at run time.

The historical table below used the CUDA 12.9 fixture build for the native window. Production used CUDA 13.1 on this machine. A same-input replay on the production build took 6.06 ms for Q8 and 4.25 ms for FP16 without tracing. `build_window.sh` now links the engine’s window objects directly. [Matched build, kernel and wall timings](../joint/steady-timing.md)

The table uses the native register-tiled attention, corrected RoPE and tuned in-register Q8 reduction on the private meeting. It averages the two independent process medians, with four paired trials per process.

| Native model input | Q8 solo ms/window | FP16 solo ms/window | Q8 4 windows + encoder ms | FP16 4 windows + encoder ms |
|---|---:|---:|---:|---:|
| First, 265 rows | 2.876 | 2.469 | 42.13 | 40.84 |
| Steady, 530 rows | 4.595 | 4.254 | 49.31 | 47.93 |
| Final, 451 rows | 3.796 | 3.447 | 46.76 | 45.37 |

Across nine independent public windows from AMI and NOTSOFAR, FP16 and Q8 differed by 0.000663 mean absolute probability over 149,384 emitted speaker-slot values. The maximum difference was 0.06296, and 50 values crossed 0.5. Both produced 71 excerpt-local turns, of which 60 had identical endpoints. The largest boundary shift was 80 ms. Against the released SDK, native Q8 achieved 0.00000396 mean absolute probability difference and reproduced 70 of 71 turns exactly, with one endpoint shifting by 10 ms. Inputs for both variants include the same SDK speaker-cache rows, so this test isolates arithmetic within each window. Whole-meeting benchmark and accuracy results use each variant’s own cache.

The following adds fixtures from the public recordings prepared by `tests/diarization/accuracy/prepare.py`. The `capture_windows.sh` script uses the v0.3.1 run-chunk capture adapter. It retains the first three windows and window 247 when present. The scorer crops context and padded rows, runs the v3-offline on/off hysteresis and duration rules separately on each excerpt, and compares local turns. For whole-recording turns, the recording must instead propagate its own cache and carry the postprocessor across windows.

```sh
exp=tests/diarization/projections
out=scratch/diarization/projections
pub=scratch/diarization/accuracy
"$exp/build_window.sh" "$out"
(
  flock 9
  nvidia-smi
  "$exp/capture_windows.sh" "$sdk" "$diar" "$out/public" \
    MTG_32101 "$pub/MTG_32101/audio.wav" MTG_32346 "$pub/MTG_32346/audio.wav" \
    ami_en2002d_2132 "$pub/ami_en2002d_2132/audio.wav"
  "$exp/run_windows.sh" "$out" "$diar" "$asr" "$wav" "$out/full" "$out"/public/*.bin
) 9>scratch/diarization/gpu.lock
```

[Per-window timing, replay and accuracy results](../results/q8-fp16-native-windows.json)
