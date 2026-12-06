# GPU kernel overlap and projection time

The ten-minute recording contains six ASR chunks and 29 diarization windows. The selected schedule allows up to 52 ASR chunks per batch, prepares upcoming ASR input, gives diarization the high-priority stream, and limits queued diarization windows to two. The excerpt therefore exercises at most six independent chunks. Nsight Systems 2025.1.3 captured actual CUDA kernel start and end times inside the measured call on an RTX 5070 Ti.

## Concurrent execution

| Precision | ASR kernel time | Diarization kernel time | Both active | Share of diarization kernel time overlapping ASR |
|---|---:|---:|---:|---:|
| Q8 | 332.57 ms | 207.60 ms | 179.26 ms | 86.35% |
| FP16 | 301.46 ms | 153.61 ms | 131.82 ms | 85.82% |

Each branch's time is the union of its GPU kernel intervals. Their intersection measures simultaneous kernel execution. Kernel names unique to the ASR and diarizer establish stream ownership for generic CUTLASS kernels. Graph-node activities are required. Copies, host work and gaps between kernels are excluded. Node instrumentation changes scheduling and latency. Measure end-to-end speed in separate uninstrumented runs.

## Isolated projection time

The same recording ran through the diarizer alone while ASR was idle. These sums cover the 27 interior full-cache windows. Each has 2,128 incoming mel frames and the same speaker-head dispatch geometry. The first and last windows have different context lengths. Both precisions process the same number of windows and share the checkpoint stored in Q8_0 format.

| GPU kernel stage | Q8 calls | Q8 ms | FP16 calls | FP16 ms |
|---|---:|---:|---:|---:|
| Q8 activation quantization | 3,402 | 5.16 | 54 | 0.07 |
| Q8 matrix product including scales, bias and reduction | 3,402 | 106.27 | 54 | 0.59 |
| Separate Q8 split-K reduction | 0 | 0.00 | 0 | 0.00 |
| FP32 to FP16 input cast | 0 | 0.00 | 3,348 | 7.76 |
| FP16 CUTLASS matrix product | 0 | 0.00 | 3,348 | 46.12 |
| FP16 to FP32 output cast plus bias | 0 | 0.00 | 3,348 | 12.08 |
| Other diarization kernels | 7,101 | 53.40 | 7,101 | 53.21 |
| **All diarization kernels** | **13,905** | **164.82** | **17,253** | **119.83** |

Q8 activation quantization occupied 5.16 ms (3.1% of isolated Q8 kernel time). The FP16 path spent 19.92 ms across input/output conversions, fused output bias and its remaining small Q8 quantizers. Its product kernels occupied 46.71 ms compared with 106.27 ms for Q8. Q8 multiplies blocks of 32 INT8 values on the tensor cores, converts integer partials to FP32, applies weight and activation scales for each block, and combines partial sums in registers. FP16 expands eligible weights once at model load, then uses a CUTLASS FP16 projection. The reported duration covers each fused kernel as a whole. Separating its multiply, rescaling, bias and accumulation costs requires instruction-level profiling. Other diarization kernels include attention, layer normalization, convolution and speaker-cache updates.

A trace of the earlier Q8 implementation exposed a separate split-K reduction. At decoder width two during concurrent ASR it used 58.49 ms over 3,654 calls, with another 34.94 ms in activation quantization. The selected Q8 code vectorizes quantization and performs the ordered reduction inside the matrix product. The earlier capture had a different ASR schedule and inter-branch contention. The JSON contains all input-window and steady-window totals for each capture. [Kernel results](../results/native-kernel-traces.json)

The archived session profile used CUDA 13.1. The original captured-window microbenchmark used CUDA 12.9. Compare the same build and model scope when relating kernel sums to wall time. [Same-run accounting and compiler diagnosis](steady-timing.md)

## Reproduce

From the repository root, provide 16 kHz audio and the two local weight files. Each capture requires a fresh output prefix. To collect an isolated run, replace `profile` with `profile-diar`. Repeat each command with `q8` or `fp16` and its own prefix.

```sh
tests/diarization/joint/profile_overlap.sh "$WAV" "$ASR_WEIGHTS" "$DIAR_GGUF" \
    q8 52 2 1 diar profile scratch/diarization/q8-selected-profile
```

The wrapper uses the native joint benchmark's CUDA Profiler API range, requests graph-node tracing and disables GPU event-completion tracing. It retains the raw Nsight files in the chosen scratch directory. The JSON contains durations, counts and hardware/schedule metadata.
