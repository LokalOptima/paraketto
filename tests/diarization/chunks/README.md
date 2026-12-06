# Cross-chunk CUTLASS decoder benchmark

This experiment batches independent Paraketto chunks while Nemotron processes the same recording. The runner builds an instrumented copy of the engine under `scratch/diarization/chunks/build`. The library now provides the same batched decoder, and the meeting API selects it for offline transcription. [Decisions, timing table and next experiments](../../../docs/diarization-optimization-review.md)

## Implementation

Paraketto encodes chunks in input order. For an offline group, it copies each chunk’s 640-wide projected encoder output into a separate slot on the GPU. The batched graph gathers one encoder frame per row and runs the existing CUTLASS LSTM, predictor projection and output projection GEMMs. The benchmark fixes the 640→640 projection to the scalar tile configuration across widths. Each row has its own token, frame position, emission count and recurrent state. Only a nonblank token commits new recurrent state for that row. A graph may skip the predictor when every live row can reuse its previous projection. Each graph iteration returns the token/duration pair for every row in one copy and one host wait.

Once every row finishes, the benchmark reconstructs words in source order using each chunk’s own silence-trim map and invokes its chunk-completion callbacks. A one-chunk request uses the scalar decoder. The full sweep reserves space for the widest group once. At the Ultra engine’s 1,510-frame capacity, the additional FP16 arena would occupy 7.52 MiB for four rows or 97.74 MiB for 52. This excludes graph objects, the small control and result buffers, and model weights.

## Reproduction

Use the parent benchmark’s pinned SDK, Ultra weights and Nemotron GGUF on an idle GPU. Build the tuned `local_quant4` module as described in the Q8 experiment. Omitting `PARAKETTO_Q8_MODULE` selects the shipped SDK implementation. Check the module when reproducing timings. [SDK setup](../README.md) · [Q8 build instructions](../q8/README.md)

From the repository root, set `sdk`, `wav`, `asr`, `diar` and `module` to those local paths. For the length comparison use a 30-second single chunk, the first ten minutes and the entire meeting. Run each command separately on an idle GPU.

```sh
export PARAKETTO_Q8_MODULE="$module"
runner=tests/diarization/chunks/run.sh
"$runner" "$sdk" "$wav" "$asr" "$diar" /tmp/chunks.csv sweep
"$runner" "$sdk" "$wav" "$asr" "$diar" /tmp/chunks-confirm.csv confirm
"$runner" "$sdk" "$wav" "$asr" "$diar" /tmp/pace4.csv pace-4
"$runner" "$sdk" "$wav" "$asr" "$diar" /tmp/pace2.csv pace-2
"$runner" "$sdk" "$wav" "$asr" "$diar" /tmp/decoder-gemms.csv gemm
```

- `sweep` runs four interleaved repetitions at widths 1, 4, 8, 16 and the available chunk count up to 64. Widths exceeding the available chunks collapse. It pairs standalone ASR with unrestricted joint inference at each width, and includes the previous two-window cap at width 1. `confirm` reverses the initial configuration order in a fresh process.
- `narrow` and `narrow-confirm` interleave widths 2 and 3 in both standalone and joint operation. Use separate processes to reverse the initial order. [Independent follow-up](../results/cross-chunk-narrow.csv)
- `mel-ahead` and `mel-ahead-confirm` compare CPU framing serially and one chunk ahead, at width two, in standalone and joint operation. [Lookahead trials](../results/mel-lookahead.csv)
- `pace-N` compares standalone ASR and three joint schedules at a fixed group width. Window starts during a decoding phase are unrestricted, limited to two, or limited to twice the number of rows requested. Starts during preprocessing and encoding are unrestricted in all schedules. The sidecar ending in `.diar.csv` times four runs of Nemotron alone with identical frontend and state settings.
- `gemm` times the three ASR decoder GEMM shapes at 1, 4, 8, 16 and 52 rows. A warm CUDA Graph replays 64 identical operations eight times inside a CUDA event interval. Order alternates across four passes. This isolates the warm kernel cost with reused operands. End-to-end CSVs capture the full decoder’s bias, activation, argmax, command handling, memory traffic and synchronization.
- The model comparisons use a conventional scalar ASR and serial SDK reference in each process. They require exact transcript and timestamp JSON, ordered turns, word masks and the full scalar token/duration/frame-advance trace (blanks included). The `.sha256` sidecar covers the first four outputs in that order. Compare it to the shipped Q8 reference in a fresh process on the same host. [Cross-process reference](../q8/README.md#reproduction)

The timing starts with resident models and decoded PCM. `first_chunk_s` is measured to the first chunk-completion callback, or to the return of single-chunk decoding where the engine has no intermediate callback. `asr_s` includes timestamp serialization. `total_s` also includes the wait for Nemotron and the join. The per-window admission gate releases at the end of ASR decoding, just before timestamp serialization.

[Per-trial results](../results/cross-chunk.csv) · [Decoder GEMM measurements](../results/cross-chunk-gemm.csv) · [Standalone Nemotron trials](../results/cross-chunk-diar.csv)
