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

Each suite warms both models and runs four interleaved repetitions per configuration. Nemotron uses the stateful `v3-offline` preset. The CPU frontend uses eight workers in measured runs. The runner compares every transcript, timestamp record, speaker turn and word assignment with serial inference using the conventional decoder and the original single-worker frontend. Every joint run must execute the same number of Nemotron windows as the reference. The CSV's total includes the final word-to-speaker join. Loading weights, decoding the input file and writing the CSV are outside the timer.

## Measurements and next experiment

The initial tests on an RTX 5070 Ti used one 87 min 11.5 s meeting. Both models completed in 4.69 s with the conventional decoder. Restricting Nemotron to preprocessing and encoding took 4.41 s. With one CUDA Graph replay per TDT step and a high-priority Paraketto stream, unrestricted concurrency took 3.86 s against 3.14 s for the same ASR configuration alone. All 11,659 word assignments and 1,380 turns matched the serial reference. Output equality measures preservation of the reference prediction on this file. Diarization accuracy requires recordings with independently annotated speakers. [Trial medians and measurement boundaries](results/phase-overlap-results.json)

In the original matched runs, concurrent work added 0.30 s to encoding and 0.33 s to decoding. We tested keeping the token, frame position and LSTM state on the GPU for two or four steps per CPU wait. Four steps cut the wait count from 25,697 to 6,444. All 25,697 token and duration decisions, the source timestamps and the speaker assignments matched the serial reference. Joint wall time stayed around 3.89 s. The one-step graph remains the measured baseline. [Multi-step experiments](multistep/README.md)

The branch build reproduced the 0.72 s gap. Across four trials the medians were 3.17 s for ASR alone at high priority, 3.89 s together at high ASR priority and 4.06 s together at normal priority. During the high-priority joint runs, ASR finished in 3.60 s and Nemotron finished last. Profile Nemotron’s final GPU windows and the time it spends sharing the GPU with the ASR encoder. [Branch rerun](results/branch-matched.csv)

The earlier comparison includes Nemotron, NVIDIA Sortformer v2, the Paraketto layer-5 head, and Reverb. The JSON records pairwise speaker agreement after label permutation and the intersection-over-union of speech activity. [Four-model comparison](results/model-agreement.json)

## Native diarizer milestones

1. Feed the vendor encoder from a CUDA frontend and verify mel frames at file boundaries, silence and partial windows. Start with separate 128-band projections. The Paraketto and Nemotron frame grids can differ by 80 samples, and replacing only the Nemotron filterbank changed 47.5 s of speaker activity on the test recording. Share FFT results only at matching frame centers with identical input samples and padding. [Filterbank substitution experiment](results/mel-filterbank-comparison.json)
2. Reproduce one encoder window. The model stacks eight mel frames, projects 1024 features to 512, runs 31 pre-norm Transformer blocks with split-half RoPE, and expands each encoder position back to eight 10 ms frames. Compare intermediate tensors, cache rows and eight independent speaker probabilities against the pinned SDK before tuning. Give the two models separate mutable workspaces, stream-bound GEMM state and filterbank storage.
3. Reproduce the complete stateful session and turn postprocessing. The preset uses 264 cache frames, a 264-frame chunk, refresh 188, no FIFO and one frame each of left and right context on the 80 ms grid. Verify first, steady-state and final windows, speaker identity across windows, overlap, silence and final flush. Tune the feed-forward GEMMs and attention at the observed window sizes under joint load.
4. Expose the speaker turns and word assignments through the library and CLI. Measure cold file-to-result latency as well as warm compute time. Use held-out annotated meetings for speaker confusion, missed speech and false alarms.
