# Paraketto and Nemotron on one GPU

Review checkpoint for the local `diarization` branch, 2026-12-06. The target is a timestamped, speaker-labeled meeting transcript in the time the same Paraketto configuration takes on its own. Use paired measurements on the same input. Also report the fastest joint time overall and the time to the first decoded chunk. A slower transcription baseline can make the apparent cost of diarization look smaller.

## Native implementation and final decisions

All eight planned experiments and integration steps are complete on `diarization`. On the 87-minute meeting, the fastest tested native policy returns a speaker-labeled transcript in **2.645 s**, versus **2.029 s** for the same ASR decoder alone. The extra 0.616 s comes chiefly from slowing ASR while both workloads use the GPU. The two-precision word assignments differed on 22 of 11,659 words. On five independent public meetings, native FP16 scored 20.322% strict diarization error versus 20.331% for native Q8 and 20.351% for the released SDK. These are measurements on one GPU and a small public corpus. [Paired latency and memory](../tests/diarization/joint/README.md) · [Accuracy and scoring](../tests/diarization/accuracy/README.md)

| Step | Outcome |
|---|---|
| 1. ASR batch widths | Width 2 beat 3 in both paired SDK trials; after the native port the offline throughput optimum moved to width 52. [SDK trials](../tests/diarization/results/cross-chunk-narrow.csv) · [Native sweep](../tests/diarization/results/native-joint-timings.csv) |
| 2. Precision under concurrent encoder load | Verified Q8 relative to the SDK, compared both precisions under actual ASR, and selected FP16 for faster joint output. The original Q8_0 GGUF feeds both. [Matched window experiment](../tests/diarization/projections/README.md) |
| 3. One-chunk ASR lookahead | Prepare the next chunk on a CPU worker while encoding; the final policy enables it. [Implementation](../src/paraketto.h) |
| 4. Native frontend and shared FFT | All 66,963,328 Nemotron features matched. Two compatible filterbanks benefit from FFT reuse, but the deployed ASR frame grid and arithmetic differ, so share PCM and retain separate features. [Frontend checks](../tests/diarization/frontend/README.md) |
| 5. Native Sortformer and state | The native window runs end-to-end. Every one of the 248 SDK cache inputs matched when replayed with the SDK’s embeddings and probabilities; free-running model outputs have small numerical differences. [Window parity](../tests/diarization/native/README.md) · [Cache replay](../tests/diarization/state/README.md) |
| 6. Kernels and scheduling | Ship fused tiled attention, the tuned INT8 path, captured steady windows, two in flight and higher priority for the diarizer; the trial residual/normalization fusion had a marginal wall-time effect. [Unprofiled sweeps](../tests/diarization/joint/README.md) · [Node trace](../tests/diarization/joint/kernel-profiling.md) |
| 7. Accuracy, latency and memory | Scored five NOTSOFAR meetings and one AMI excerpt, cross-checked DER with NIST, and measured short, ten-minute and full-meeting warm latency, fresh-process wall time and memory. [Accuracy](../tests/diarization/accuracy/README.md) · [Timing](../tests/diarization/joint/README.md) |
| 8. Library and CLI | `transcribe_meeting` and `--diarize --jsonl` expose text, turns, word spans and candidate IDs. V2, V3 and Ultra reproduced their plain transcript on both ASR backends at all three lengths. [Usage](../README.md#speaker-labeled-meeting-transcripts) |

A follow-up reconciled the CUDA 12.9 window benchmark with the CUDA 13.1 production profile. At 530 rows, stock Q8 took 4.57 ms in the former and 6.06 ms in the latter. An experimental CUDA 13.1 launch hint eliminated Q8 spills, reached 4.41 ms and produced the identical speaker-labeled meeting in 2.674 s. Production FP16 remains the fastest measured joint policy at 2.645 s. [Matched kernel and wall timings](../tests/diarization/joint/steady-timing.md)

If the remaining latency gap warrants another iteration, profile ASR encoder throughput under the final concurrent schedule and measure joint wall time against the 2.029 s standalone baseline. For accuracy on the user's own meetings, a small hand-labeled sample of interruptions and overlaps would give a direct word-speaker score. The current public evaluation supplies a broader baseline.

## Earlier SDK experiments

**Historical SDK checkpoint.** Use two ASR chunks per batch with unrestricted Nemotron window starts for the next joint test. On the full meeting, the speaker-labeled result took **3.289 s**, down from **3.576 s** with the previous scalar schedule. Matching transcription alone took **2.777 s**, leaving **0.512 s** of overhead. Fifty-two chunks gave the fastest transcription-only result at **2.245 s**. These settings apply to the benchmark.

The intended input is a recorded meeting. The user supplies participant and topic context during transcript cleanup and then extracts notes. Speaker labels are additional evidence for that cleanup. For the test meeting, use three participants as the human interpretation. The user identified the uncertain sound as a yawn. The performance oracle preserves the SDK’s automatic-count output, including 5.02 seconds assigned to a fourth slot. On jointly single-speaker frames after label permutation, Nemotron agreed 99.24% with NVIDIA Sortformer v2, 89.15% with the Paraketto head and 87.29% with Reverb. A labeled reference is still needed to rank their accuracy. [Model comparison and denominator](../tests/diarization/results/model-agreement.json)

## Decisions and evidence

| Decision | Basis |
|---|---|
| Keep Paraketto Ultra FP16 on CUTLASS and Nemotron 3 Diarization Q8 as the reference pair. | In the benchmark each model consumes the same resident PCM. Paraketto supplies text and source-mapped word times. The independent, stateful Sortformer supplies speaker intervals. A CPU join assigns speakers by overlap with each word’s original audio spans. |
| Keep each model’s feature computation for now. | The frame grids can differ by 80 samples. Substituting only Paraketto’s mel filterbank changed 47.5 seconds of speaker activity on this recording. Share source audio immediately. Share FFT results only after checking frame centers, window samples and boundary padding. [Filterbank experiment](../tests/diarization/results/mel-filterbank-comparison.json) |
| Keep the single-step ASR CUDA Graph and reuse the predictor after blanks. Batch independent chunks for offline decoding. | Four consecutive steps from one chunk cut CPU waits from 25,697 to 6,444, yet joint time stayed around 3.89 s. Independent chunks let the same GEMMs handle many decisions at once. The new benchmark pins the 640→640 predictor projection to the scalar CUTLASS configuration at every width. [Multistep trials](../tests/diarization/multistep/README.md) |
| Keep 256-second CPU lookahead for the Nemotron frontend and the tuned Q8 projection as the control for new work. | Lookahead reduced the wait for Nemotron’s first window from 700 to 29 ms. The Q8 changes removed 500 separate split-K reductions across four profiled windows. In the previous full-meeting sweep, joint time was 3.705 s with shipped Q8, 3.619 s with tuned Q8, and 3.578 s with tuned Q8 and a two-start cap per scalar decoding phase. The four reference output hashes matched the shipped SDK. [Frontend measurements](../tests/diarization/README.md#pipelining-the-nemotron-frontend) · [Q8 results](../tests/diarization/q8/README.md) |
| Keep CPU control over when windows start while moving speaker state to the GPU in the native port. | Admission needs a launch decision. It can operate without copying speaker caches or probabilities back to the CPU between windows. The current benchmark uses the SDK’s stateful window path. GPU-resident speaker state is proposed work. |
| Evaluate precision in the concurrent pipeline. | The earlier scalar decoder made ASR finish last. With batched decoding, Nemotron finishes last. Compare both completion times and their join before selecting FP16 or Q8. Use the existing Q8 checkpoint for the personal, noncommercial tool. |

## What changed when we batched independent ASR chunks

First full sweep on the RTX 5070 Ti, median of four interleaved runs per mode. The 87 min 11.5 s meeting has 52 ASR chunks and 248 Nemotron windows. Both models and the PCM were resident. Joint time includes timestamp serialization and the speaker join. The first chunk column is the time to the ASR chunk-completion callback during joint inference.

| Chunks per decode batch | Decoder iterations | ASR alone | ASR ready during joint run | Joined output | First chunk during joint run |
|---:|---:|---:|---:|---:|---:|
| 1, two-window cap | 25,697 | 3.165 s | 3.574 s | 3.576 s | 0.092 s |
| 1, unrestricted | 25,697 | 3.165 s | 3.622 s | 3.624 s | 0.091 s |
| 4, unrestricted | 7,273 | 2.523 s | 2.813 s | 3.417 s | 0.231 s |
| 8, unrestricted | 4,050 | 2.393 s | 2.635 s | 3.440 s | 0.408 s |
| 16, unrestricted | 2,336 | 2.318 s | 2.505 s | 3.480 s | 0.758 s |
| 52, unrestricted | 614 | 2.245 s | 2.407 s | 3.500 s | 2.357 s |

At width 52 the standalone decoder phase fell from 950 ms to 36 ms. The two LSTM GEMMs each still use 40 thread blocks. In the isolated warm kernel test, increasing the row count from 1 to 52 took the LSTM GEMM from 5.27 to 5.83 µs, decoder projection from 3.52 to 3.94 µs, and output projection from 7.36 to 8.97 µs. The same tile count makes batching economical. The complete iteration also includes row handling, prediction when any active row needs it, argmax and a host wait. These are measurements of Paraketto’s decoder, separate from the proposed Nemotron precision comparison.

The wider batches left more diarization work outstanding. At width 4, a median of 81 windows started after ASR released the admission gate. At width 52 that rose to 137. At width 4 the labeled output still took about 0.89 s longer than the matching standalone ASR. Optimizing to match today’s fastest standalone ASR is a more demanding target than beating yesterday’s joint time.

On the first 10 minutes, all six chunks together gave 0.276 s standalone and 0.377 s joined, versus 0.351 s and 0.403 s for unrestricted scalar decoding. The 30-second clip had one chunk and used the scalar path, taking 16 ms standalone and 22 ms joined. All three inputs come from the same meeting. All timed runs compare frame, token, duration and advance for every decision, plus transcript and timestamp JSON. Joint runs also check the ordered turns and per-word speaker masks. On the full meeting that covers 25,697 decisions, 1,380 turns and 11,659 word assignments. This benchmark uses the SDK’s inferred speaker activity throughout.

### Independent repeat and pacing follow-up

Reversing the full sweep’s starting order in a fresh process reproduced the joint ranking. Widths 4, 8, 16 and 52 took 3.392, 3.429, 3.466 and 3.497 s. The scalar two-window control took 3.573 s. We then checked the smaller batch of two because four was the lowest batched width in that sweep. Each row below is a separate four-trial process. The limits apply only during the decoding phase of a group.

| Chunks per batch | ASR alone | Both, unrestricted | Both, cap 2 | Both, cap twice batch width | First chunk, unrestricted |
|---:|---:|---:|---:|---:|---:|
| 2 | 2.777 s | **3.289 s** | 3.562 s | 3.316 s | 0.143 s |
| 4 | 2.521 s | 3.401 s | 3.556 s | 3.397 s | 0.226 s |

At width 2, ASR finished in 3.179 s alongside Nemotron. The diarizer took 3.287 s and a median of 24 windows started after the admission gate was released. At width 4, capping starts at two made ASR ready 53 ms earlier but delayed the joined result by 155 ms. The 4 ms separation between unrestricted and cap-eight at width 4 is smaller than the variation across the independent width-four runs. Keep unrestricted starts as the simpler control for batched decoding. Running the optimized diarizer by itself took about 2.10 s. The joint result is still about 1.04 s above the fastest transcription-only result in the main sweep. [Standalone diarizer trials](../tests/diarization/results/cross-chunk-diar.csv)

The independently repeated and pacing processes also reproduced the original shipped SDK’s reference hashes for the transcript, timestamp JSON, ordered turns and word speaker masks. The follow-up compared widths 2 and 3 in two independently started processes, reversing the initial order. Their respective joined medians were 3.284 vs 3.345 s, then 3.326 vs 3.330 s. Width 2 also produced the first chunk about 46 ms earlier in both runs. Carry width 2 into joint integration. The second process puts the throughput difference within a few milliseconds. All 32 runs passed the original parity checks. [Paired trials](../tests/diarization/results/cross-chunk-narrow.csv)

This sweep predates promotion of the batched decoder, the native Sortformer and Paraketto mel lookahead. The primary evidence is the warm, in-process comparison on one RTX 5070 Ti and Core i7-12700. [Runner and reproduction](../tests/diarization/chunks/README.md) · [Per-trial wall times and equality checks](../tests/diarization/results/cross-chunk.csv) · [Per-kernel measurements](../tests/diarization/results/cross-chunk-gemm.csv)

## Questions for review

- Does the first decoded chunk matter for this offline note-taking workflow? Compare widths using the joined output for throughput, and the callback column for an interactive client.
- How much GPU time can Nemotron recover during Paraketto encoding? Counting windows that start after ASR gives a direct check on which change reduces the tail. Compare the same-width ASR baseline whenever reporting the remaining gap.
- Does an FP16 projection still win after including conversions, simultaneous ASR encoding and the full window’s attention and cache work? Which posterior and turn differences would need an annotated accuracy check before using it?

## Original experiments and decision criteria

1. **Measure Nemotron’s four linear projections under encoder load.** At 265 and 530 positions, compare tuned Q8 against FP16 CUTLASS for 512→1536 (QKV), 512→512 (attention output), 512→2048 and 2048→512 (feed-forward). Check those lengths against the instrumented SDK windows. Use the same input, warm state, work count and stream settings. Include per-call Q8 input quantization, bias and output conversions required by each path. Account for one-time FP16 weight conversion and extra VRAM separately. Measure projection throughput alone and while a real ASR encoder runs, and the change to ASR encoder time. Advance a candidate to a complete window if the concurrent measurements justify it. Check intermediate activations and speaker posteriors, then time the whole meeting with the best joint batch width.
2. **Port one native Sortformer window, then a stateful session.** Use the SDK as the oracle for first, steady-state and last windows. Verify cache updates, speaker identity across windows, overlap, silence and final flushing. Keep per-session cache and the GPU graph’s inputs on the device. Retain the ability to pace window starts independently of readback. Test the complete join and both model finish times after each porting stage. [Native milestones](../tests/diarization/README.md#native-diarizer-milestones)
3. **Overlap Paraketto host framing with the preceding chunk’s encoder.** The current mel phase includes CPU silence handling and framing, an upload and GPU FFT/mel normalization. One trace measured 1.065 GB of frame uploads and 111 ms of copy time in a roughly 0.32 s phase. Give a one-chunk worker its own buffers and source map. Add pinned buffers and event-ordered device slots if overlapping copies or FFT work. Compare host prep, GPU time, first chunk and joint wall time and keep timestamp JSON identical. Re-measure before moving framing to CUDA. [Current preprocessing](../src/mel.h)
4. **Validate the path before making it a product default.** Repeat on another meeting and on short recordings, with separate measurements for fresh-process file-to-result, warm first chunk and warm joined output. Production integration needs a bounded offline batch policy, scalar behavior for a single chunk and progressive callbacks where needed. For a precision or model change, measure speaker confusion, missed speech and false alarms on independently labeled recordings. Matching the SDK on one meeting establishes reproducibility of its predictions.
