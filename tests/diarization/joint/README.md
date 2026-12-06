# Native meeting inference on one GPU

The file CLI and the library load one copy of each model and share the decoded 16 kHz PCM. Paraketto supplies the words and original sample spans. Nemotron computes its own frame grid and speaker probabilities. The library joins answers on the original timeline, preserving ties and uncovered words. Production inference needs the GGUF and Paraketto weights. The NVIDIA SDK is used only to build the reference fixtures.

## Results on the RTX 5070 Ti

The selected offline policy uses FP16 projections from the Q8_0 GGUF, a higher-priority diarization stream, a two-window queue, an ASR batch limit of 52 and one-chunk CPU lookahead. On the 87-minute recording, the speaker-labeled result took **2.645 s** with models and PCM resident. The same ASR configuration alone took **2.029 s**, leaving **0.616 s (30.4%)** of overhead. Speaker inference finished at 1.423 s in the joint run; the ASR stream continued to 2.644 s. Running the two measured standalone paths in sequence would take about 3.128 s. The selected batch holds this whole recording, so its first ASR callback arrives at 2.644 s. Smaller groups publish earlier: width 4 with ASR priority delivered the first chunk at about 0.23 s and the full result at 2.80 s. Applications can set `MeetingOptions::decoder_batch_width`.

| Recording | Warm ASR, matched | Warm FP16 diarizer alone | Warm joint | Fresh plain CLI (scalar at time of test) | Fresh joint CLI |
|---|---:|---:|---:|---:|---:|
| 30 seconds | 0.016 s | 0.006 s | 0.018 s | 0.361 s | 0.418 s |
| 10 minutes | 0.255 s | 0.126 s | 0.323 s | 0.695 s | 0.746 s |
| 87 min 11.5 s | 2.029 s | 1.099 s | 2.645 s | 3.750 s | 3.346 s |

Warm full-meeting medians pool eight alternating-order trials in two fresh processes. The individual joint medians were 2.641 s and 2.650 s (rounded). The two shorter warm inputs have four trials each. Fresh-process measurements use three trials per length. On the original 48 kHz stereo full file, sampled peak GPU use above the pre-process baseline rose from 1,917 to 2,237 MiB with diarization, and median peak host RSS rose from 1,424 to 1,428 MiB. These cold trials predate automatic file batching and used the original scalar plain CLI. Serializing the full speaker JSON adds 2.5 ms to the warm library result. [Raw warm trials](../results/native-joint-timings.csv) · [Cold timings and memory](../results/native-cold-start.csv)

A subsequent plain-file CLI comparison ran the original 48 kHz stereo WAV directly through `./paraketto.cuda --model ultra test_meeting.wav`. Across four fresh processes per build in alternating order with warm filesystem caches, automatic batching reduced median inference from 3.113 to 2.023 s and process-to-exit time from 3.735 to 2.625 s. All eight transcript hashes matched. [Plain CLI trials](../results/automatic-file-cli.csv)

Tuned, native INT8 Q8 took **2.988 s joint** and **1.546 s alone** on the full recording in the same schedule. A separate priority/depth sweep also favored width 52, high diarizer priority and depth 2 for Q8. FP16 needs an additional 87.19 MiB for the 124 expanded projection matrices. The two arithmetic paths changed the speaker candidates on 22 of 11,659 words; four slots were active, including brief activity in a fourth slot on this three-person recording. The SDK RTTM has millisecond resolution. [Word and turn comparison](../results/native-meeting-agreement.json) · [Independent public accuracy](../accuracy/README.md)

Native graph execution with unlimited window submission slowed the matched ASR workload in the initial scheduling sweep. Bounding the queue and prioritizing the diarizer at large ASR batch sizes gave the best wall time in the final sweep. In the ten-minute node trace, 85.82% of FP16 diarization kernel time overlapped an ASR kernel. Fusing each residual add with the following normalization removed 62 graph nodes and changed the joint median by only 7 ms, with overlapping ranges; we kept the simpler separate kernels. [Kernel activity and precision breakdown](kernel-profiling.md) · [Residual fusion comparison](../results/native-residual-norm.json)

## Reproduce the timings

Use the normal release CUDA build and set `wav` to the meeting WAV. Set `cache` to a directory containing both published weight files. Use an otherwise idle GPU. The final arguments set the ASR chunk batch limit, in-flight diarization windows, one-chunk CPU lookahead, and which CUDA stream has high priority.

```bash
make scratch/diarization/native-joint paraketto.cuda
cache="${XDG_CACHE_HOME:-$HOME/.cache}/paraketto"
asr="$cache/paraketto-ultra-fp16.bin"
diar="$cache/Nemotron-3-Diarization.q8_0.gguf"
out=scratch/diarization/joint-acceptance
mkdir -p "$out"
nvidia-smi
scratch/diarization/native-joint "$wav" "$asr" "$diar" "$out/fp16.csv" fp16 selected 52 2 1 diar
scratch/diarization/native-joint "$wav" "$asr" "$diar" "$out/fp16-repeat.csv" fp16 selected-confirm 52 2 1 diar
scratch/diarization/native-joint "$wav" "$asr" "$diar" "$out/q8.csv" q8 selected 52 2 1 diar
uv run python tests/diarization/joint/cold.py ./paraketto.cuda "$cache" "$out/cold.csv" "$wav"
```

`selected` warms the models and alternates the order of four repetitions. `selected-confirm` reverses the initial order in a fresh process. `final` sweeps batch widths and CPU lookahead, and `tune` sweeps width, priority and the maximum number of windows in flight. `suite` exercises eager and CUDA Graph execution and queue depths 0, 1, 2 and 4. In all schedules each precision must match its serial reference for the complete transcript, sample times, turns and word labels. The SDK and independent public references supply the separate accuracy checks. [Public meeting evaluation](../accuracy/README.md)

Warm `ready_s` ends when the library can return the complete structured result. `json_s` measures its subsequent serialization. Timings exclude loading weights and audio. The session reuses the steady graphs for its two speaker-cache buffers across recordings. The engine executes partial and startup windows at their exact shapes. A limit of two windows bounds launch lead using CUDA events. Recurring speaker state stays on the GPU, and each window transfers two bytes of activity flags per emitted 10 ms frame back to the host for turn postprocessing.

The cold runner starts a fresh CLI for every file and measures through process exit with stdout redirected. It includes decoding and resampling the original input, both model loads when requested, first graph capture, inference and output. Filesystem caches are warm. Peak host RSS comes from `wait4`; GPU peak is device use above the pre-process baseline sampled through NVML at 5 ms intervals. The published cold CSV used the scalar plain CLI of that revision. Current CLI builds automatically batch long files. The warm comparison measures both paths with the same fast decoder.
