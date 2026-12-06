# Paraketto and Nemotron on one GPU

This development benchmark measures the time from an in-memory meeting recording to a timestamped, speaker-attributed transcript. Paraketto Ultra produces words and source-sample spans. A second thread feeds the same 16 kHz PCM to Nemotron 3 Diarization. Each word receives the speaker with the greatest duration of overlap across its source spans. Ties retain all equally supported speakers, and uncovered words have an empty assignment.

## Reproduce the comparison

Use the repository's normal Linux CUDA/CUTLASS build environment, Paraketto Ultra FP16 weights, and the extracted **NeMo-Speech.cpp v0.3.1 Linux x86_64 CUDA SDK**. The benchmark hooks two internal C++ functions in that SDK to count or gate GPU windows and parallelize the CPU mel frontend. The normal engine build has no SDK dependency. The tested model is the Q8 Nemotron 3 Diarization GGUF with SHA-256 `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1`. [Pinned SDK release](https://github.com/NVIDIA/NeMo-Speech.cpp/releases/tag/v0.3.1)

From the repository root, with the GPU idle, run

```sh
tests/diarization/run.sh /path/to/nemo-sdk meeting-16k.wav \
    /path/to/paraketto-ultra-fp16.bin /path/to/nemotron.gguf \
    /tmp/diarization-matched.csv matched
```

The runner accepts WAVs supported by the engine. A preconverted mono WAV gives the most direct comparison with the saved experiments. The output CSV contains durations, window and turn counts, and equality flags. It opens the output path for writing, so choose a new path for each run.

- `matched` measures the graph decoder at high priority with and without diarization, plus concurrent decoding at ordinary priority.
- `phases` compares unrestricted concurrency, restrictions on the preprocessing/encoding/decoding phases, and ASR stream priority with the conventional decoder.
- `graphs` compares conventional and graph decoding both alone and under concurrency, including phase restrictions.

The matched, phase and graph comparisons warm both models and run four interleaved repetitions per configuration. Nemotron uses the stateful `v3-offline` preset. The CPU frontend uses eight workers in measured runs. The runner compares every transcript, timestamp record, speaker turn and word assignment with serial inference using the conventional decoder and the original single-worker frontend. Every joint run must execute the same number of Nemotron windows as the reference. The CSV's total includes the final word-to-speaker join. Loading weights, decoding the input file and writing the CSV are outside the timer.

## Batching independent Paraketto chunks

The cross-chunk experiment compares scalar decoding with groups of up to 52 chunks on the full meeting, including time to the first chunk. [Benchmark and reproduction](chunks/README.md) · [Decision record and next experiments](../../docs/diarization-optimization-review.md)

## Tuning the Nemotron CUDA projections

The optional Q8 module changes how the diarizer computes and reduces each matrix product. The joint benchmark also tests how many Nemotron windows can start during ASR decoding. The kernel comparison checks outputs against the original SDK across processes. [Kernel variants, measurements and reproduction](q8/README.md)

## Pipelining the Nemotron frontend

On the 87 min 11.5 s meeting, the first Nemotron model window used to wait about 700 ms for the whole recording's features. The benchmark can now push 256 seconds of audio at a time. While the GPU processes one block, a CPU worker uses the pinned SDK extractor on the original PCM for the next block. The SDK still runs its 248 stateful windows in order. Only one future block is buffered. The first block uses the existing parallel frontend. Warmup checks the prepared buffers against SDK features byte for byte, including the final partial block.

These are unprofiled medians from eight trials per mode across two processes on an RTX 5070 Ti and Core i7-12700. Models and decoded audio were resident. Total time includes timestamp serialization and the speaker join. The last column runs from the return of ASR **including** timestamp serialization to the availability of the joined result. Each column has its own median.

| Mode | First Nemotron window | ASR ready | Both outputs ready | Time after ASR |
|---|---:|---:|---:|---:|
| Paraketto alone | — | 3.167 s | — | — |
| Whole recording in one push | 700 ms | 3.614 s | 3.902 s | 289 ms |
| 256-second blocks, one block ahead | 29 ms | 3.684 s | **3.691 s** | **11 ms** |
| 1024-second blocks, one block ahead | 141 ms | 3.665 s | 3.711 s | 55 ms |

Simply pushing synchronous 256-second blocks also started the first window at 29 ms, but took 3.919 s total against a 3.901 s whole-file control in that process. The 256-second lookahead won in both independent processes, with 3.688 s and 3.701 s medians against 3.898 s and 3.906 s. All 11,659 word assignments, the complete transcript and timestamp JSON, and all 1,380 turns matched the serial reference. The raw timing CSV contains no meeting content. [Trial results](results/window-timings.csv)

### What the GPU was doing

Nsight Systems captured four complete steady-state windows at two points in the whole-file baseline. Windows 244–247 ran after ASR returned. Nemotron spent 23.49 ms in kernels across those four windows. The quantized matrix multiplies took 11.08 ms, their split-K reductions took 2.28 ms and input quantization took 1.79 ms. Together these accounted for 64.5% of kernel time. Flash attention and its correction kernel took another 3.21 ms. Eight device-to-host copies spent 24.19 ms in the CPU API calls and 0.13 ms transferring data on the GPU. Those CPU calls include waiting for inference results and overlap GPU work.

In windows 86–89, both models had kernels executing for 45.35 ms of the 71.15 ms inside the four measured calls. Across the four **unprofiled** whole-file control trials in the block-size comparison, a Nemotron window spent a median 32.1 ms in the SDK when at least 80% of its call overlapped the ASR encoding phase, and 7.6 ms when at least 80% overlapped decoding. These are elapsed times on the host. The next GPU experiment is to benchmark the Q8 matrix multiply, input quantization and split-K reduction at these window sizes while Paraketto is running. Lookahead leaves about 0.52 s over standalone ASR, with both outputs finishing close together. [GPU capture measurements](results/window-captures.json)

### Reproduce the window experiments

Pass `windows` to the runner for synchronous pushes and `pipeline` for one-block lookahead. Both write a second CSV with the suffix `.windows.csv` containing each model call's start and end relative to the joint timer and its overlap with the encoder and decoder phases. Run the same suite again in a fresh process for independent measurements.

For a kernel trace use the following command after building the benchmark. The `capture` suite runs a single joint trial and brackets up to four SDK calls with the CUDA profiler API and NVTX. The default range ends before the final partial window on long recordings. Set `PARAKETTO_CAPTURE_FIRST=86` for the shared range on this meeting. Use separate output paths for each capture. Nsight start and stop overhead can inflate the full trial by over a second. Use unprofiled runs to measure wall time.

```sh
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
    --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o /tmp/nemotron-tail tests/diarization/run.sh /path/to/nemo-sdk meeting-16k.wav \
    /path/to/paraketto-ultra-fp16.bin /path/to/nemotron.gguf /tmp/tail.csv capture
nsys stats --report cuda_gpu_kern_sum /tmp/nemotron-tail.nsys-rep
```

## Earlier measurements

The initial tests on an RTX 5070 Ti used one 87 min 11.5 s meeting. Both models completed in 4.69 s with the conventional decoder. Restricting Nemotron to preprocessing and encoding took 4.41 s. With one CUDA Graph replay per TDT step and a high-priority Paraketto stream, unrestricted concurrency took 3.86 s against 3.14 s for the same ASR configuration alone. All 11,659 word assignments and 1,380 turns matched the serial reference. Output equality measures preservation of the reference prediction on this file. Diarization accuracy requires recordings with independently annotated speakers. [Trial medians and measurement boundaries](results/phase-overlap-results.json)

In the original matched runs, concurrent work added 0.30 s to encoding and 0.33 s to decoding. We tested keeping the token, frame position and LSTM state on the GPU for two or four steps per CPU wait. Four steps cut the wait count from 25,697 to 6,444. All 25,697 token and duration decisions, the source timestamps and the speaker assignments matched the serial reference. Joint wall time stayed around 3.89 s. The one-step graph remains the measured baseline. [Multi-step experiments](multistep/README.md)

The branch build reproduced the 0.72 s gap. Across four trials the medians were 3.17 s for ASR alone at high priority, 3.89 s together at high ASR priority and 4.06 s together at normal priority. During the high-priority joint runs, ASR finished in 3.60 s and Nemotron finished last. [Branch rerun](results/branch-matched.csv)

The earlier comparison includes Nemotron, NVIDIA Sortformer v2, the Paraketto layer-5 head, and Reverb. The JSON records pairwise speaker agreement after label permutation and the intersection-over-union of speech activity. [Four-model comparison](results/model-agreement.json)

## Native diarizer milestones

1. Feed the vendor encoder from a CUDA frontend and verify mel frames at file boundaries, silence and partial windows. Start with separate 128-band projections. The Paraketto and Nemotron frame grids can differ by 80 samples, and replacing only the Nemotron filterbank changed 47.5 s of speaker activity on the test recording. Share FFT results only at matching frame centers with identical input samples and padding. [Filterbank substitution experiment](results/mel-filterbank-comparison.json)
2. Reproduce one encoder window. The model stacks eight mel frames, projects 1024 features to 512, runs 31 pre-norm Transformer blocks with split-half RoPE, and expands each encoder position back to eight 10 ms frames. Compare intermediate tensors, cache rows and eight independent speaker probabilities against the pinned SDK before tuning. Give the two models separate mutable workspaces, stream-bound GEMM state and filterbank storage.
3. Reproduce the complete stateful session and turn postprocessing. The preset uses 264 cache frames, a 264-frame chunk, refresh 188, no FIFO and one frame each of left and right context on the 80 ms grid. Verify first, steady-state and final windows, speaker identity across windows, overlap, silence and final flush. Tune the feed-forward GEMMs and attention at the observed window sizes under joint load.
4. Expose the speaker turns and word assignments through the library and CLI. Measure cold file-to-result latency as well as warm compute time. Use held-out annotated meetings for speaker confusion, missed speech and false alarms.
