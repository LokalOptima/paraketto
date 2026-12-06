# Speaker accuracy on public meeting recordings

The comparison uses identical Nemotron 3 Diarization Q8_0 weights and original 16 kHz audio across two implementations. The control is the released NeMo-Speech.cpp v0.3.1 CUDA executable with its `v3-offline` preset. The native harness calls `paraketto.cuda --model ultra --diarize --jsonl --diarization-weights GGUF` with `--diarization-precision q8` or `--diarization-precision fp16` explicitly. Both use the speaker turns and per-word candidates returned by the shipping CLI. Neither run receives the reference speaker count. [SDK release](https://github.com/NVIDIA/NeMo-Speech.cpp/releases/tag/v0.3.1)

Five full meetings are from Microsoft's NOTSOFAR-1 public evaluation set, version `240825.1_eval_full_with_GT`. Each uses the distant single-channel `sc_meetup_0/ch0.wav` recording. The first three, midpoint and last of 129 sorted meeting IDs were selected before inference. The first three meetings have the same four participants. The five meetings collectively contain ten distinct labeled speakers in three participant groups. The additional 60-second AMI EN2002d mix-headset excerpt and its reference come from the pinned SDK fixture. Its fourth participant speaks briefly. The AMI excerpt is scored separately. [NOTSOFAR evaluation files](https://huggingface.co/datasets/microsoft/NOTSOFAR/tree/ba8fd0f034ce185fe4d24f47e53b4b8194795f07/benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG) · [AMI fixture provenance](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/test_files/diar)

## Results

Strict DER on the 60-second AMI fixture and the five NOTSOFAR evaluation files was measured on an RTX 5070 Ti.

| Recording | Reference speakers | SDK Q8 | Native Q8 | Native FP16 |
|---|---:|---:|---:|---:|
| ami_en2002d_2132 | 4 | 23.710% | 23.710% | 23.731% |
| MTG_32000 | 4 | 12.766% | 12.766% | 13.006% |
| MTG_32003 | 4 | 13.180% | 13.145% | 13.195% |
| MTG_32004 | 4 | 14.351% | 14.338% | 13.268% |
| MTG_32101 | 7 | 31.462% | 31.418% | 31.924% |
| MTG_32346 | 4 | 20.976% | 20.979% | 20.860% |
| **NOTSOFAR pooled** | 4–7 | **20.351%** | **20.331%** | **20.322%** |

Across 32 minutes 40 seconds of NOTSOFAR audio, the references contain 706.3 seconds of overlapping speech and 2,760.6 speaker-seconds of speech. The secondary collar retains 942.9 seconds of wall time for scoring. All three implementations assigned three speaker IDs on the four-person AMI excerpt. The unmatched participant has 0.7 seconds of annotated speech.

| NOTSOFAR pooled measure | SDK Q8 | Native Q8 | Native FP16 |
|---|---:|---:|---:|
| DER with ±250 ms collar | 5.185% | 5.149% | 5.044% |
| Single correct speaker, all 7,949 reference-timed words | 57.240% | 57.190% | 57.076% |
| True speaker in candidates, all reference-timed words | 90.879% | 90.930% | 91.068% |
| Single correct speaker, 4,679 matched Ultra words | 77.602% | 77.623% | 77.816% |
| True speaker in candidates, matched Ultra words | 99.209% | 99.166% | 99.081% |

Among the 4,679 matched ASR words, the native Q8 output had 3,632 uniquely correct assignments, 30 wrong single assignments, 1,010 ties and 7 uncovered words. The correct speaker appeared in 1,008 tied sets. A transcript cleanup model can use those tied speaker IDs to narrow the alternatives during overlap. The full word text and sample spans matched between the two native precision modes on all six recordings. Per-meeting components, counts and denominators are in [results.json](results.json).

## Scoring

The full WAV duration is scored, including silence and simultaneous speech. Reference activity comes from NOTSOFAR's published utterance boundaries or the AMI reference RTTM. Touching and overlapping turns of the same speaker are merged. Each recording gets a one-to-one assignment of anonymous output speakers to reference speakers that maximizes coactive time. DER divides missed speaker-seconds, false-alarm speaker-seconds and confused speaker-seconds by total reference speaker-seconds. The primary metric includes turn boundaries. The secondary metric excludes 250 milliseconds on each side of every reference turn boundary. Totals pool speaker-seconds across the five NOTSOFAR recordings. NIST md-eval-22 independently reproduced all three aggregate error components for both collar settings using these merged turns and full-file UEMs. [NIST scoring tool](https://github.com/nryant/dscore/blob/e02f949ac6592279300a2c33d03daf9e0c12fd27/scorelib/md-eval-22.pl)

Word attribution uses the speaker mapping from strict DER. The first measure uses every lexical word with a published positive-duration reference interval and its reference speaker. The second uses actual Paraketto Ultra words that can be paired unambiguously to a reference word. Both normalized spellings must match and their midpoint times must be within 750 ms, with a unique match in both directions. The matched subset favors clearly recognized words. Words that fail this pairing stay outside its denominator. This diagnostic can be read alongside a benchmark's full speaker-attributed WER. [NOTSOFAR challenge scoring](https://github.com/microsoft/NOTSOFAR1-Challenge)

A word goes to the speaker with the most overlapping samples across its source spans. An exact tie returns the candidate set, including simultaneous talkers. A zero-duration emission uses a one-sample point lookup at its recorded start. We count uniquely correct, wrong, tied and uncovered assignments separately. A second measure credits a tied set if it contains the true speaker. The scorer also checks every native word's emitted candidate set against the turn timeline.

## Reproduce

From the repository root with the usual native build dependencies, SciPy, the vendor CUDA executable, and the two model files available, run

```sh
data=scratch/diarization/accuracy
make paraketto.cuda
python3 tests/diarization/accuracy/prepare.py "$data"
nvidia-smi
python3 tests/diarization/accuracy/predict.py "$data" \
    --sdk-cli "$NEMO_SPEECH_CLI" --gguf "$NEMOTRON_GGUF" \
    --native-cli ./paraketto.cuda \
    --ultra-weights "$PARAKETTO_ULTRA_WEIGHTS"
python3 tests/diarization/accuracy/score.py "$data" --models sdk native fp16 --out "$data/results.json"
```

Preparation writes the pinned public sources and SHA-256 digests to `manifest.json`. Prediction and scoring run locally. The model SHA-256 values for the published run are `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1` for the GGUF and `e75307d287c6c34a5a1811a8f50db518299c55a524ff37359a3b974982362dc4` for Paraketto Ultra.

To repeat the independent DER verification, download the pinned NIST script linked in the scoring section and pass its local path to `score.py --nist-check`. This checks the three error components and reference duration within 0.1 milliseconds for every listed system and collar.
