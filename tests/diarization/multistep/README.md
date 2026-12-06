# GPU decoder steps per CPU wait

Paraketto Ultra ordinarily reads one token and one duration from the GPU per TDT step. These experiments run two or four sequential decisions per CUDA Graph replay. The GPU tracks the current frame, previous token, emissions per frame and LSTM state. A group can end partway through its final chunk. Padded slots produce no token or timestamp.

## Results on the RTX 5070 Ti

Each row gives the median joint wall time in seconds from four interleaved runs on the same 87-minute recording. The one-step control ran in each process. The packaged runner rebuilds the CUDA kernel object to share the exact argmax implementation. Compare candidates with the control in the same row. Timings include timestamp serialization and assigning each word to a speaker. Weights and 16 kHz PCM were resident.

| GPU implementation | One step | Two steps | Four steps |
|---|---:|---:|---:|
| Unrolled graph | 3.885 | 3.907 | 3.930 |
| Skip the predictor after blanks | 3.889 | 3.875 | 3.883 |
| Fuse selection, state commit and next input | 3.889 | 3.884 | 3.880 |
| Blank-skipping graph, fresh process | 3.884 | 3.897 | 3.900 |
| Fused graph, fresh process | 3.892 | 3.892 | 3.895 |
| Fused graph, packaged runner | 3.873 | 3.883 | 3.887 |

Host waits were **25,697**, **12,862** and **6,444**, respectively. Grouping by chunk explains the partially filled groups. Every run matched the text, timestamp JSON, 1,380 speaker turns and 11,659 word assignments. In the confirmation warmups, every decoder decision also matched the conventional decoder, including blanks, durations, source chunk, encoder frame and actual frame advance. Small gains in the first conditional and fused trials disappeared in the independent repeats. Keep the one-step graph for this workload. [Raw timing and parity results](../results/multistep.csv)

## Reproduction

The test uses the parent benchmark's pinned SDK and models and the CUDA 13 runtime API for its conditional nodes. GNU patch, Python 3 and the repository's normal CUTLASS build environment are required. The runner instruments temporary copies of five existing files and imports the engine's own predictor and argmax reduction into the benchmark. The regular builds and standard one-step execution stay independent of these experiments.

From the repository root, with the GPU idle, run

```sh
uv run python tests/diarization/multistep/run.py fused /path/to/nemo-sdk meeting-16k.wav \
    /path/to/paraketto-ultra-fp16.bin /path/to/nemotron.gguf /tmp/decoder-fused.csv
```

- `direct` unrolls the graph. The group’s first slot can reuse the previous prediction. Later slots recompute it even after a blank.
- `conditional` skips those redundant predictor calls using a device-set CUDA Graph condition.
- `fused` also combines argmax, the decoder decision, recurrent-state commit and preparation of the next input in a single kernel.

Use `--quick` for one repetition per configuration or `--confirm` to reverse trial order. The runner performs an exact trace comparison in warmup, then disables the trace while timing. The original process repeats in the table used the three joint modes and one solo control. The packaged runner includes matched solo measurements at every width. [CUDA conditional graph nodes](https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes/)
