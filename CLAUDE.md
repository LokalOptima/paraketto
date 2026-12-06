# paraketto — agent notes

C++/CUDA speech-to-text engine for NVIDIA Parakeet TDT 0.6B (V2 English, V3 multilingual)
and Moondream Parakeet Ultra (V3 architecture).
No Python at runtime; Python (via uv) is only for benchmarks and weight tooling.

## Build

- Canonical build is the **Makefile**: `make paraketto.cuda` (CUTLASS FP16),
  `make paraketto.cublas` (cuBLAS FP16). Bare `make` builds CUTLASS FP16.
- GPU arch is auto-detected from `nvidia-smi`; override with `ARCH=sm_XX`.
- Needs the `third_party/cutlass` submodule (`git submodule update --init third_party/cutlass`).
- Needs `pkg-config`, `libswresample-dev` and `libavutil-dev` for FFmpeg-equivalent
  24/44.1/48 kHz CPU/GPU audio conversion. `make test-audio-resample` also needs `ffmpeg`.
- ASR runs in FP16. The diarizer loads NVIDIA's Q8_0 GGUF and runs its projections in FP16 by default or Q8 with `--diarize-precision q8`. Retired ASR variants are preserved under `archive/2026-11-13/*` tags.
- `CMakeLists.txt` is a secondary build for embedding `paraketto_lib` in other
  projects. Keep it in sync when adding sources.
- The current Linux app lives in the separate `LokalOptima/gtk-paraketto` repository
  and embeds `paraketto_lib`. The old `linux-app` desktop and `paraketto-service`
  are retired. Keep the standalone CLI and its HTTP server/browser UI.
- The Sony recorder importer only transfers and verifies files, then safely ejects
  the recorder. It must not start automatic transcription or depend on this engine.

## GPU etiquette

Other agents may be using the GPU. Run `nvidia-smi` before benchmarks or inference runs.
Compilation is CPU-only and always safe.

## Weights & data

- The CLI accepts `--model v2|v3|ultra`; selection lives in
  `src/model_selection.h`. It defaults to Ultra. Lookup prefers
  the preset filename beside the executable, then the XDG user cache. An explicit
  `--cache-dir DIR` searches and downloads directly in DIR for both model types.
  Use the published filenames in that directory. The CLI checks the transcription
  header against the selected preset's architecture.
- The CLI downloads V2, V3, Ultra, and the optional Nemotron diarizer from a pinned
  revision of the `localoptima/paraketto` Hugging Face repo, verifying each SHA-256
  before caching it. `scripts/export_ultra_weights.py` reproduces the Ultra binary.
  `--diarize` adds the Nemotron GGUF to the requested models.
  Binary formats are versioned — `make check-weights` validates the V2 benchmark weights;
  `scripts/repack_weights.py` migrates old files.
- Benchmark data: `make download-data` (English) / `make download-data-v3` (de/it/fr FLEURS)
  into `data/` (gitignored).

## Benchmarks / tests

- Benchmark harnesses: `make bench-cuda|bench-cublas|bench-v3`.
- Ultra converter checks: `uv run python -m unittest discover -s tests -p test_ultra_conversion.py`.
- Selector checks: `make test-model-selection test-model-selection-cli`.
- Forced cuBLAS fallback check: `make test-cublas-fallback`.
- Audio dispatch calibration: `make bench-audio-dispatch` (includes transfers;
  see README for separate first-use runs).
- Regression testing with statistical confidence: `tests/bench_regression.py`
  (`--save baseline.json` then `--compare`; baselines are machine-specific, gitignored).
- WER numbers in README come from these harnesses — update README tables when they change.

## Conventions

- `scratch/` is gitignored working space for one-off experiments and notes.
- `blog.md` is the development worklog — significant changes get an entry (see /commit-and-blog).
- Commit completed, validated work in coherent increments before reporting it
  finished; include required new files, tests and documentation. Push only when requested.
- `scripts/weight_format.py` defines the FP16 tensor order for both exporters
  and the legacy repacker; keep it consistent with `src/weights.cpp`.
