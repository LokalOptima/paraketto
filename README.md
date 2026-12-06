<p align="center">
  <img src="paraketto.png" width="256" alt="parakettő">
</p>

# parakettő

Speech-to-text inference for NVIDIA's [Parakeet TDT 0.6B](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), written in C++ with custom CUDA kernels. No frameworks, no Python at runtime.

- **V2**, **V3** and **Ultra** — select architecture and weights with `--model v2|v3|ultra`
- **1,993× realtime end to end** for an 87-minute meeting with Ultra on an RTX 5070 Ti. [File benchmark](#fast-file-transcription)
- Custom CUDA/CUTLASS inference; FFmpeg-equivalent CPU/GPU conversion for 24/44.1/48 kHz audio
- Long audio support — files >120s auto-split at silence boundaries
- Low VRAM: approximately 1.8 GB
- ~240ms warm startup
- Builtin HTTP server with web UI (microphone + file upload)

```
WAV (16/24/44.1/48 kHz mono/stereo) → 16 kHz mono → mel spectrogram → conformer encoder → TDT greedy decoder → text
```

## Performance

### Fast file transcription

```bash
./paraketto.cuda meeting.wav > meeting.txt
```

The CLI chooses the decoder for each file. Recordings up to and including 120 seconds use one chunk. Longer recordings split near quiet points and decode in groups of up to 52 chunks. The command writes the transcript to stdout and timing to stderr.

On an RTX 5070 Ti, Paraketto Ultra (CUTLASS FP16) transcribed **87 min 11.5 s** of 48 kHz stereo audio in **2.625 s end to end**. RTFx is the audio duration divided by elapsed time.

| File decoder | Inference (RTFx) | Full command (RTFx) |
|---|---:|---:|
| Previous, one chunk at a time | 3.113 s (1,681×) | 3.735 s (1,401×) |
| Current, automatic batching | 2.023 s (2,586×) | 2.625 s (1,993×) |

Timings are medians of four fresh CLI runs per decoder, with alternating run order and a warm filesystem cache. Full-command time includes model loading, audio conversion and writing the transcript. All eight runs produced byte-identical text. [Per-run timings](tests/diarization/results/automatic-file-cli.csv)

With FP16 speaker diarization enabled, the same meeting took **3.346 s end to end (1,564× realtime)** in a separate three-run CLI benchmark. [Speaker-labeled meeting benchmarks](tests/diarization/joint/README.md#results-on-the-rtx-5070-ti)

### V2 benchmarks at batch size 1

Recorded V2 results on RTX 5070 Ti, batch size 1. Two FP16 GEMM backends: **CUTLASS** (`libcudart.so`, no cuBLAS dependency) and **cuBLAS** (requires `libcublas.so`). Audio conversion also links `libswresample` and `libavutil`. FFT, mel filterbank, LayerNorm, convolutions, SiLU, GLU, LSTM, and greedy decoding run on custom CUDA kernels in both backends. The separate Ultra comparison below uses different weights.

```
                 CUTLASS (no cuBLAS)            cuBLAS (+ libcublas)
              ────────────────────────────   ────────────────────────────
               RTFx    WER    Audio  Time     RTFx    WER    Audio  Time
librispeech   1109x   1.38%   896s  808ms    1048x   1.38%   896s  854ms
earnings22     957x  11.37%   253s  264ms     973x  11.37%   253s  260ms
long          1355x   1.64%  5578s  4.12s    1356x   1.63%  5578s  4.11s
difficult     1189x  20.99%   509s  428ms    1223x  21.07%   509s  416ms
              ────────────────────────────   ────────────────────────────
Total         1288x          7236s  5.62s    1282x          7236s  5.64s
```

### Startup time

Time from process start to first inference, measured with `tests/bench_startup.py`:

```
                startup (cold / warm)
CUTLASS:       600ms / 240ms      paraketto-fp16.bin (1.2 GB)
cuBLAS:        620ms / 240ms      paraketto-fp16.bin (1.2 GB)
```

Cold = weight files not in OS page cache. Warm = cached.

### Test machine

```
┌───────────┬────────────────────────────────────────────────────────────────┐
│ CPU       │ Intel Core i7-12700 — 2.1 GHz base / 4.9 GHz boost, 25 MB L3   │
│ RAM       │ Corsair Vengeance LPX 32 GB DDR4-3200 CL16, dual ch, 51.2 GB/s │
│ GPU       │ NVIDIA GeForce RTX 5070 Ti — 16 GB GDDR7, 896 GB/s, 2452 MHz   │
│ Storage   │ Samsung 970 EVO 1 TB NVMe — PCIe 3.0 x4, 3400/2500 MB/s r/w    │
└───────────┴────────────────────────────────────────────────────────────────┘
```

## Backends

Two FP16 CUDA backends, same driver and weight loader. Both support all three model presets:

| Binary | GEMM backend |
|--------|-------------|
| `paraketto.cuda` (default build) | CUTLASS FP16 (custom-tuned) |
| `paraketto.cublas` | cuBLAS/cuBLASLt FP16 |

| Model flag | Architecture | Default weights |
|---|---|---|
| `--model v2` | V2, English | `paraketto-fp16.bin` |
| `--model v3` | V3, multilingual | `paraketto-v3-fp16.bin` |
| `--model ultra` (default) | V3, multilingual; Moondream checkpoint | `paraketto-ultra-fp16.bin` |

By default the CLI looks beside the executable, then in `$XDG_CACHE_HOME/paraketto/` (normally `~/.cache/paraketto/`). To use a separate set of weights for a test, give the CLI one directory:

```bash
./paraketto.cuda --cache-dir ./test-models --diarize meeting.wav
```

`--cache-dir DIR` uses that exact directory for both models. It reuses files with their published names and downloads only missing models needed for the command. For a persistent user cache, set `XDG_CACHE_HOME` to the parent of the `paraketto/` directory.

To test a local checkpoint, place it in a separate cache directory under the filename for its preset. A symlink works. The diarizer uses `Nemotron-3-Diarization.q8_0.gguf` in the same directory.

On first use the CLI downloads the selected weights from a pinned revision of our Hugging Face model repo. It verifies the SHA-256 before caching the file. [Runtime weights](https://huggingface.co/localoptima/paraketto/tree/main)

For a shared cache, give readers access to the directory. Downloaded files are created with mode `0644` subject to the downloader's umask. Concurrent first runs share the completed download. On filesystems that require a named temporary file, the next attempt discards an interrupted transfer before retrying.

FP8 inference, quantization, calibration, and kernel experiments are preserved
at the `archive/2026-11-13/fp8-ultra` tag. The ASR engine uses FP16. Retired
TensorRT, FP8, no-CUDA, S1 and Linux service variants have matching
`archive/2026-11-13/*` tags rather than maintained branches.

The TDT decoder supplies word timestamps on the original recording timeline. Forced alignment and the clickable playback client are available on `codex/word-timestamps`.

### Speaker-labeled meeting transcripts

Add `--diarize` to run Nemotron 3 Diarization alongside transcription on the same GPU. The CLI writes one line per speaker change. A speaker keeps the same label throughout a file, and a blank line separates recordings.

```bash
./paraketto.cuda --diarize meeting.wav > meeting.txt
```

```text
S1: Can everyone hear me?
S2: Yes.
S1: Great. Let's start.
```

A tie appears as `S1 or S2:`, and `S?:` marks words with no matching speaker. When you pass several WAVs, each readable transcript starts with its input path. An empty transcript is marked `[No transcribed words]`. Add `--jsonl` for word times, speaker activity (including overlap), and all candidate labels. Each JSON line includes the input path in `file`, in command-line order.

```bash
./paraketto.cuda --diarize --jsonl meeting.wav > meeting.jsonl
```

The 102 MiB Nemotron GGUF uses the same cache as the transcription weights. FP16 is the default projection precision. To test Q8 with the same file, add `--diarize-precision q8`. [Hosted checkpoint](https://huggingface.co/localoptima/paraketto/blob/main/Nemotron-3-Diarization.q8_0.gguf)

`text` is the transcript. `turns` contains the intervals where each numbered speaker was active. `words` contains each word, its original sample spans and the speaker IDs tied for the most overlap. An empty `speakers` array means no turn covered that word. Speaker numbers start at one and reset for each file. Divide sample coordinates by 16,000 to get seconds, including for files recorded at other rates. Turns can overlap. [Accuracy on labeled meetings](tests/diarization/accuracy/README.md)

The current Linux dictation app is
[gtk-paraketto](https://github.com/LokalOptima/gtk-paraketto). Its
`paraketto-desktop` executable embeds this engine as `paraketto_lib` and handles
recording, dictionary corrections and S1 cleanup in its own process. The older,
same-named desktop application and `paraketto-service` from `linux-app` are
retired and preserved at `archive/2026-11-13/linux-app`.

The supported entry points are the standalone `paraketto.cuda`/`paraketto.cublas`
CLI, their HTTP server with browser UI, and `paraketto_lib` for embedding.
None needs the retired session service, Silero/ggml, SQLite or GStreamer.
The separate Sony recorder importer only transfers and verifies recordings and
safely ejects the device; it does not start transcription. Saved audio can be
transcribed explicitly with the CLI or browser UI.

## Quick start

### Prerequisites

- Linux, an NVIDIA GPU (Ampere or newer), and CUDA toolkit 12+ with `nvcc` support for your GPU
- Git, a C++17 compiler and GNU Make
- `pkg-config`, `libswresample-dev` and `libavutil-dev` (Debian/Ubuntu package names)
- `curl` (for auto-downloading weights at runtime)

The benchmarks also use `wget`, Python 3.10+ and [uv](https://docs.astral.sh/uv/). Embedding the library uses CMake.

### Build & run

These commands build the CLI and write a speaker-labeled transcript to `meeting.txt`.

```bash
git clone --recurse-submodules https://github.com/LokalOptima/paraketto.git
cd paraketto
make paraketto.cuda
./paraketto.cuda --diarize /path/to/meeting.wav > meeting.txt
```

Replace `/path/to/meeting.wav` with your recording. The first run downloads about 1.36 GB of Ultra and Nemotron weights into the user cache. Later runs reuse them. The transcript goes to `meeting.txt`, and progress goes to the terminal. Add `--jsonl` for word timings and speaker activity. [Output formats](#speaker-labeled-meeting-transcripts)

For transcription alone, run `./paraketto.cuda audio.wav`. If you already cloned the repo without submodules, run `git submodule update --init third_party/cutlass` before building.

24, 44.1 and 48 kHz WAVs can be passed directly, including mono/stereo int16 and
float32 PCM. Both the CPU and CUDA paths match
`ffmpeg -i input.wav -ac 1 -ar 16000 -c:a pcm_s16le output.wav` exactly in the
reference tests: filtering, mixing order, boundaries, sample count and rounding.
24 kHz now uses this FFmpeg-equivalent converter instead of the older FIR filter.
16 kHz keeps its native decoding path and needs no resampling.

Conversion automatically selects CPU for short inputs and CUDA for longer inputs.
The cutoffs below are tuned to the i7-12700 / RTX 5070 Ti, including per-call
allocation, transfers, synchronization and cleanup. CUDA starts at the listed
duration; first-use cutoffs include coefficient extraction and lazy kernel loading.
The CUDA context is already initialized by the inference pipeline.

| Input | First CUDA use, per rate | Warm int16 | Warm float32 |
|---|---:|---:|---:|
| 24 kHz mono | 6 s | 2.25 s | 2.25 s |
| 24 kHz stereo | 3 s | 1.25 s | 1.25 s |
| 44.1 kHz mono | 10 s | 1.25 s | 1.25 s |
| 44.1 kHz stereo | 2.5 s | 0.625 s | 0.75 s |
| 48 kHz mono | 12 s | 1.25 s | 1.25 s |
| 48 kHz stereo | 3 s | 0.625 s | 0.75 s |

These are measured defaults, not a guarantee across different hardware or load.
There is no runtime calibration penalty for short clips. FFmpeg's public API
supplies exact coefficients once per rate and the output length from a small
phase-aligned tail; CUDA filters and mixes every output sample on the GPU.
Conversion stages bounded blocks (under 54 MiB of GPU workspace even for stereo
float32), so multi-hour RIFF WAVs need no full-size GPU allocation or temporary
converted file. The library's `read_wav` and `read_wav_from_memory` return 16 kHz
mono samples; `Pipeline::transcribe` expects that normalized format.

The CLI reports `audio load/convert` separately from inference. The HTTP API
also returns `audio_load_time_s` alongside `inference_time_s`. Process startup,
file loading and conversion must be included separately for end-to-end RTFx.

The engine links FFmpeg libraries but does not launch the FFmpeg executable.
The executable is needed only for command-level equivalence tests:

```bash
make test-audio-resample  # requires ffmpeg for byte-for-byte reference comparisons
make bench-audio-dispatch # forced CPU, forced CUDA, and automatic; all three input rates
python3 tests/bench_audio_resample.py recorder-44k-stereo.wav
python3 tests/bench_audio_resample.py --ffmpeg obs-48k-stereo.wav
```

For first-use timing, run each backend in a separate process so one cannot warm
the other's allocator or coefficients. Arguments are backend, rate, channels,
float32 (0/1), and duration in seconds; the warmed benchmark also verifies that
automatic, forced CPU and forced CUDA output samples are identical:

```bash
./scratch/bench_audio_dispatch cpu 44100 2 0 2.5
./scratch/bench_audio_dispatch gpu 44100 2 0 2.5
./scratch/bench_audio_dispatch 48000 # warm sweep for one rate
```

On the RTX 5070 Ti test machine, conversion of a 9,754-second stereo int16
recording took **0.429 s with CUDA versus 1.905 s with libswresample** (medians
of three interleaved runs, warm file cache). Both include output allocation;
CUDA also includes both transfers and synchronization. CUDA initialization is
separate because transcription already initializes it for the model. Every
output sample matched in all three runs. All 156,066,610 PCM samples of the full
recording also matched the FFmpeg command byte-for-byte. The benchmark refuses
to report a successful GPU comparison if any sample differs.
The full V2 CLI took **6.97 s / 1,400× RTFx**, including startup, loading and
conversion (median of three runs, 6.93–7.00 s).

For a 7,900.779-second OBS recording at 48 kHz stereo int16, the same shared CUDA
resampler took **0.344 s versus 1.667 s with libswresample**, a **4.9× speedup**
(three interleaved runs pinned to a performance core, warm file cache). Its 100-tap,
single-phase filter uses the same coefficient extraction, arithmetic, mixing and
boundary handling as the 44.1 kHz path. All **126,412,459 output samples** matched
the FFmpeg command exactly, including the fractional tail.

With normal CPU scheduling, fresh conversion processes including startup, WAV
reading and raw PCM writing took **0.721 s native versus 5.470 s with FFmpeg**
(three interleaved runs, medians, warm file cache: **7.6× faster**). The `--ffmpeg`
benchmark option checks every output byte after each pair of runs; these times
measure conversion alone, without model loading or speech recognition.

Both backends need the CUTLASS headers in `third_party/cutlass`. The cuBLAS build uses cuBLAS for ASR and CUTLASS for the diarizer's FP16 projections. The GPU architecture is auto-detected via `nvidia-smi`. Set `make ARCH=sm_XX` when cross-compiling. [CUTLASS](https://github.com/NVIDIA/cutlass)

### Multilingual (V3)

```bash
./paraketto.cuda --model v3 audio.wav   # 25 EU languages, auto-detect
./paraketto.cublas --model v3 audio.wav # same model, cuBLAS backend
```

Supports: bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk.

### Parakeet Ultra

Moondream Parakeet Ultra is a fine-tuned V3 checkpoint with the same architecture and vocabulary. Both FP16 backends use the published `paraketto-ultra-fp16.bin` directly. To reproduce the conversion from the original Safetensors checkpoint, run the following commands. [Upstream model](https://huggingface.co/moondream/parakeet-ultra)

```bash
uvx hf download moondream/parakeet-ultra \
  --revision 73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b \
  --local-dir scratch/parakeet-ultra
uv run python scripts/export_ultra_weights.py scratch/parakeet-ultra
./paraketto.cuda audio.wav
```

The converter checks the configuration, every tensor shape, and the vocabulary;
transposes linear weights; folds convolution batch normalization; and reorders
the LSTM gates. It needs no PyTorch or NeMo. Output is approximately 1.25 GB.
The preset is reported as Ultra and the architecture as V3. The binary header
verifies architecture compatibility. Ultra and V3 share the same header layout.

Ultra uses our existing decoder and silence-based long-audio chunking. Its
auxiliary VAD head is not imported, so this does not reproduce Photon's exact
inference pipeline. FP16 needs no calibration.

Compare against the original V3 weights on the same local benchmark clips:

```bash
uv run python tests/bench_weights.py \
  --weights paraketto-ultra-fp16.bin \
  --baseline ~/.cache/paraketto/paraketto-v3-fp16.bin \
  --output scratch/ultra-benchmark.json
```

The default comparison uses the existing English and de/it/fr benchmark sets.
`--datasets` selects other local manifests, including `fleurs_german`,
`fleurs_italian`, `fleurs_french`, and `cv_{de,it,fr}_heldout` when available.
The JSON includes transcripts, WER, empty-output counts, and weight checksums.

FP16 comparison on RTX 5070 Ti, 2026-10-27 (WER %, lower is better):

| Local dataset | Clips | V3 | Ultra |
|---|---:|---:|---:|
| LibriSpeech | 100 | 1.94 | 1.64 |
| Earnings22 | 40 | 12.41 | 10.49 |
| Long audio | 50 | 1.92 | 1.78 |
| Difficult | 50 | 20.74 | 18.56 |
| FLEURS German | 347 | 6.99 | 6.43 |
| FLEURS Italian | 346 | 4.97 | 4.19 |
| FLEURS French | 332 | 6.95 | 6.63 |
| Common Voice German, held out | 25 | 0.46 | 0.46 |
| Common Voice Italian, held out | 25 | 2.90 | 2.49 |
| Common Voice French, held out | 25 | 3.77 | 3.77 |

Both models produced zero empty transcripts across 1,340 clips (5.85 hours).
Aggregate throughput was 1,152× real time for V3 and 1,150× for Ultra in a
single warmed pass; this is not a statistical speed comparison. Multilingual
WER uses the HF Open ASR Leaderboard normalizer with `num2words` expansion.

## Usage

```bash
./paraketto.cuda audio.wav               # single file
./paraketto.cuda *.wav                   # multiple files
./paraketto.cuda --diarize meeting.wav    # speaker-labeled transcript
```

### Server mode

```bash
./paraketto.cuda --server                    # listen on 0.0.0.0:8080
./paraketto.cuda --server :5001              # custom port
./paraketto.cuda --server 127.0.0.1:5001     # bind to localhost
```

All backends support the same server mode. Open `http://localhost:8080` in a browser for a web UI with microphone recording and file upload.

Recordings and uploads stay in a stack, newest first, with playback and a copy
button on each transcript. History lasts until you refresh or close the page.

### Embedding as a library (CMake)

The Makefile is the canonical build for the standalone binaries. A separate CMake build produces a static library (`paraketto_lib`) for embedding the engine in other projects — see the header comment in `CMakeLists.txt` for options (`PARAKETTO_USE_CUBLAS`, `PARAKETTO_BUILD_LIB_ONLY`). The public API is `paraketto::Pipeline` in `src/paraketto.h`.

The library never ends your process. A weights or WAV file it cannot use, and any failed CUDA call, is thrown as `paraketto::Error` (`src/common.h`), a `std::runtime_error` whose `what()` is the one line the command line prints and whose `cuda` member is the failed call's `cudaError_t` (`cudaSuccess` when the failure was not a CUDA call):

```cpp
try {
    paraketto::Pipeline stt;
    stt.init(paraketto::Weights::prefetch(path));
    text = stt.transcribe(samples, count);
} catch (const paraketto::Error& e) {
    if (e.cuda == cudaErrorMemoryAllocation) { /* the GPU is full: try again later */ }
    else { /* e.what() names the file or the CUDA call */ }
}
```

#### Choosing the offline decoder

At 16 kHz, recordings of **120 seconds or less** go directly through the single-chunk decoder. Longer recordings split at low-energy points near 100 seconds per chunk. The file CLI, with or without `--diarize`, and the library’s `transcribe_meeting` automatically decode groups of up to 52 chunks, including a smaller final group. The HTTP server and a default C++ `Pipeline` decode one chunk at a time. The encoder processes each chunk in order. Progress callbacks for batched decoding arrive when the group finishes.

For **batched transcription alone**, configure an initialized C++ `Pipeline` with the settings used for the 2.029-second Ultra run. The same call accepts a short clip or a long recording.

```cpp
stt.batch.width = 52;
stt.prepare_next_chunk = true;
stt.cuda_model.use_step_graph = true;
stt.cuda_model.reuse_prediction_after_blank = true;
auto text = stt.transcribe(samples, count, {}, true);  // also populate stt.last_timestamps
```

The library accepts batch limits from 1 to 64. Use `MeetingOptions::decoder_batch_width` to change the limit for `transcribe_meeting`. Smaller groups deliver the first progress callback sooner on long recordings. [Paired decoder timings](tests/diarization/joint/README.md)

For a speaker-labeled recording, include `diarization.h` and reuse the initialized models across files. The samples passed to both models are mono 16 kHz PCM.

```cpp
paraketto::Diarizer speakers(gguf_path);
auto meeting = paraketto::transcribe_meeting(stt, speakers, samples, count);
auto json = meeting.json();
```

A full GPU is always `cudaErrorMemoryAllocation` ("out of memory"), whether there was no room for the CUDA context (thrown by the first call in `Pipeline::init`), for the weights (`Weights::upload`), or, with the model already loaded, for a recording's mel buffers (`transcribe`). Destructors do not throw: a `Pipeline` whose `init` threw is safe to destroy and gives back what it had allocated, and a new one can be loaded in the same process afterwards. After an out-of-memory error from `transcribe` the same `Pipeline` can be used again. The command line and `--server` catch the error, print it and exit with status 1.

## HTTP API

- `GET /` — web UI (microphone recording + file upload; shows the running model/backend)
- `GET /health` — returns `{"status":"ok"}`
- `GET /info` — model name, `model_preset` (`v2`, `v3`, or `ultra`), `model_architecture` (`v2` or `v3`), numeric architecture `version`, backend (CUTLASS FP16/cuBLAS FP16), weights path, device and startup timing
- `GET /status` — readiness, server PID, live server-process and device-wide VRAM (NVML; unavailable values are omitted or `null`)
- `POST /transcribe` — multipart `file` upload, returns `{"text":"...","audio_duration_s":...,"inference_time_s":...}`
- `POST /shutdown` — gracefully stops the server

```bash
curl localhost:8080/health
curl localhost:8080/info
curl localhost:8080/status
curl -F file=@audio.wav localhost:8080/transcribe
curl -X POST localhost:8080/shutdown
```

For managed clients, `--server 127.0.0.1:0` binds an available loopback port and
prints a JSON announcement to stdout: `{"event":"ready","port":…,"pid":…}`.
Clients should then check `/status`. Request logs remain on stderr.

## Benchmarks

```bash
make bench-cuda    # WER + RTFx (CUTLASS backend)
make bench-cublas  # WER + RTFx (cuBLAS backend)
make bench-all     # both FP16 backends
make bench-v3      # WER + RTFx (V3 multilingual: de/it/fr)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  C++ CUDA · paraketto_cuda.cpp + CUTLASS FP16

┌─────────────┬──────────┬─────────┬────────┬─────────┬──────────┐
│ Dataset     │      WER │    RTFx │   Utts │   Audio │     Time │
├─────────────┼──────────┼─────────┼────────┼─────────┼──────────┤
│ librispeech │    1.38% │   1109x │    100 │    896s │    808ms │
│ earnings22  │   11.37% │    957x │     40 │    253s │    264ms │
│ long        │    1.64% │   1355x │     50 │   5578s │    4.12s │
│ difficult   │   20.99% │   1189x │     50 │    509s │    428ms │
├─────────────┼──────────┼─────────┼────────┼─────────┼──────────┤
│ Total       │          │   1288x │    240 │   7236s │    5.62s │
└─────────────┴──────────┴─────────┴────────┴─────────┴──────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  C++ cuBLAS · paraketto_cuda.cpp + cuBLAS FP16

┌─────────────┬──────────┬─────────┬────────┬─────────┬──────────┐
│ Dataset     │      WER │    RTFx │   Utts │   Audio │     Time │
├─────────────┼──────────┼─────────┼────────┼─────────┼──────────┤
│ librispeech │    1.38% │   1048x │    100 │    896s │    854ms │
│ earnings22  │   11.37% │    973x │     40 │    253s │    260ms │
│ long        │    1.63% │   1356x │     50 │   5578s │    4.11s │
│ difficult   │   21.07% │   1223x │     50 │    509s │    416ms │
├─────────────┼──────────┼─────────┼────────┼─────────┼──────────┤
│ Total       │          │   1282x │    240 │   7236s │    5.64s │
└─────────────┴──────────┴─────────┴────────┴─────────┴──────────┘
```

Correctness checks:

```bash
uv run python -m unittest discover -s tests -p test_ultra_conversion.py
make test-model-selection test-model-selection-cli
make test-cublas-fallback
```

## Project structure

```
src/paraketto_cuda.cpp    # CLI, startup, and HTTP server entry point
src/paraketto.h           # Public pipeline API, chunking, and greedy decode
src/model_defs.h          # Shared model constants, config, Weights struct
src/model_selection.h     # Presets, weight lookup and CPU architecture validation
src/conformer.h           # FP16 CudaModel definition
src/conformer.cpp         # Buffer pool, FP16 encoder, LSTM and joint decoder
src/chunk_decoder.cpp     # Batched TDT decoding for long recordings
src/chunk_kernels.cuh     # CUDA kernels for the batched decoder
src/timestamps.h          # Token and word timing on the original recording
src/diarization.h         # Public diarizer and speaker-labeled transcript API
src/diarization/          # Sortformer inference, speaker tracking and word attribution
src/weights.cpp           # Weight loading (shared by all backends)
src/gemm.h                # Unified GEMM interface (backend selected at link time)
src/cutlass_gemm.cu       # CUTLASS FP16 backend
src/cublas_gemm.cu        # cuBLAS FP16 backend
src/kernels.cu            # Custom kernels: FFT, LayerNorm, SiLU, GLU, conv, LSTM, ...
src/mel.h                 # Custom 512-point FFT + mel filterbank
src/wav.h                 # WAV reader (16/24/44.1/48 kHz mono/stereo, int16/float32)
src/audio_resample.cpp    # FFmpeg reference, exact coefficients and output length
src/audio_resample_cuda.cu # FFmpeg-equivalent GPU 24/44.1/48→16 kHz conversion and mixing
src/server.h              # HTTP server + web UI (uses cpp-httplib)
scripts/weight_format.py  # Shared FP16 tensor order and alignment
scripts/export_weights.py # ONNX → PRKT FP16 converter (V2 / V3)
scripts/export_ultra_weights.py # Safetensors → PRKT FP16 converter (Ultra)
```

## Acknowledgments

- **[Parakeet TDT 0.6B](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)** by NVIDIA — the original ASR model ([V2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) English, [V3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) multilingual). This project is a from-scratch C++/CUDA reimplementation of the inference pipeline. Model weights are used under CC-BY-4.0, Copyright NVIDIA Corporation.
- **[Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra)** by Moondream — a post-trained V3 checkpoint, also CC-BY-4.0. The optional FP16 converter preserves our V3 inference layout.
- **Nemotron 3 Diarization** by NVIDIA. Our model repo distributes NVIDIA's original Q8_0 GGUF under OpenMDW 1.1. [Model credits and licenses](https://huggingface.co/localoptima/paraketto#model-licenses)
- The diarizer's Q8 tensor-core kernels are adapted from NVIDIA's NeMo-Speech.cpp v0.3.1 under Apache-2.0. [Source](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/v0.3.1) · [License](licenses/NVIDIA-NeMo-Speech.txt)
- The diarization frontend uses Arm's MIT-licensed `logf` implementation from optimized-routines v23.01. [Source](https://github.com/ARM-software/optimized-routines/tree/v23.01/math) · [License](licenses/Arm-optimized-routines.txt)
- **[CUTLASS](https://github.com/NVIDIA/cutlass)** by NVIDIA — CUDA Templates for Linear Algebra Subroutines, used as a git submodule for FP16 GEMMs (BSD-3-Clause License, Copyright 2017-2026 NVIDIA Corporation & Affiliates)
- **[cpp-httplib](https://github.com/yhirose/cpp-httplib)** by yhirose — HTTP server (MIT License)

## References

- [TDT paper](https://arxiv.org/abs/2304.06795) — Token-and-Duration Transducer (ICML 2023)
- [FastConformer paper](https://arxiv.org/abs/2305.05084) — encoder architecture
- [V3 paper](https://arxiv.org/abs/2509.14128) — Canary-1B-v2 & Parakeet-TDT-0.6B-v3
