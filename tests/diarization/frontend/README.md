# CUDA frontend for Nemotron 3 Diarization

Each CUDA block reads a 25 ms PCM window, applies pre-emphasis and the checkpoint's symmetric Hann, computes a 512-point power spectrum and writes 128 unnormalized log-mel bands. Windows are centered on the recording's 160-sample grid. The model owns immutable FFT and sparse filterbank tables. Input and output are device pointers and callers choose the stream. The kernel uses 4 KiB of shared memory and 40 registers per thread on sm_120.

The pinned Linux SDK computes features in FP32 on the CPU. Numerical agreement requires its FFT twiddle recurrence, operation order, and float logarithm. CUDA's usual logf changed 13,370 of 384,128 mel values on a 30-second clip, with maximum error 1.91e-6 and a changed speaker boundary. The native path evaluates the MIT-licensed Arm logarithm in frontend_log.cuh to match the tested SDK's host arithmetic.

## Reproduce the SDK comparison

Build using the extracted NVIDIA NeMo-Speech.cpp v0.3.1 Linux CUDA SDK, source at NeMo-Speech.cpp commit abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8, and its matching llama.cpp checkout bd4f514db14d87fded667787a7a963bfbaa98e89. Override ARCH and CUDA_PATH when building for another GPU or toolkit.

```sh
tests/diarization/frontend/build.sh "$SDK" "$NEMO_SOURCE" "$LLAMA_SOURCE" scratch/diarization/frontend
LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6)" \
LD_LIBRARY_PATH="$SDK/lib:/usr/local/cuda/lib64" \
scratch/diarization/frontend/test_frontend /path/to/nemotron.gguf /path/to/meeting-16k.wav
```

The test compares silence, edge and center impulses, seeded noise, short waveforms, and lengths on either side of FFT/hop boundaries. The full-session test feeds 64 s + 13 samples per push, checks every returned feature against the pinned SDK and compares ordered speaker IDs and both segment boundaries. The test bridge returns features to the host SDK. The native encoder can consume the same buffer directly on device.

## Measurements

On the RTX 5070 Ti, all 528,000 synthetic values and all 66,963,328 raw mel values from the 87 min 11.5 s meeting matched exactly. All 1,380 ordered speaker turns matched. With a resident model and audio, the SDK with its stock single-thread frontend finished in 3.697 and 3.731 s. Replacing the frontend in the same SDK took 1.780 and 1.778 s, including the feature download. These timings cover diarization alone; the eight-thread CPU frontend and concurrent ASR have separate joint benchmarks.

A second native projection can consume the same spectrum where both branches request identical windows. On the first 60 s of the meeting, 6,001 aligned frames took 0.108 ms for two independent native passes and 0.059 ms for one dual-projection kernel. Timings use CUDA events, resident input/output, 20 calls per batch and eight interleaved batches per mode. Both native projections equaled their independent controls. Compared with the existing Paraketto frontend, the ASR projection's raw values differed by up to 0.00123 on the corresponding retained frames. The native session therefore uses only the Nemotron projection. Reusing the dual output for ASR would also need to preserve its frame origin, edge padding, silence compaction and per-chunk normalization.
