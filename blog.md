# Paraketto: Building a Single-Executable ASR Engine

## Goal

Replace the current Python + onnx-asr + TensorRT stack with a single compiled executable that runs NVIDIA's Parakeet TDT 0.6B V2 faster than the Python baseline. No Python, no pip, no virtualenv — just one binary and the model weights.

## Current Baseline

Our existing implementation (`src/parakeet_trt.py`) uses Python's `onnx-asr` library with TensorRT acceleration via ONNX Runtime. Benchmark results on RTX 5070 Ti:

```
librispeech: WER=1.81% RTFx=529x (40 utts, 276s audio)
earnings22:  WER=16.48% RTFx=603x (40 utts, 253s audio)
long-audio:  RTFx=874x (92s audio, 105ms mean, 5 runs)
```

---

## Research

### 1. Model Architecture

Parakeet TDT 0.6B V2 is an encoder-decoder transducer with three components: a FastConformer encoder, an LSTM prediction network, and a joint network. The "TDT" (Token-and-Duration Transducer) is the key innovation — instead of standard RNN-T which advances one frame at a time, TDT predicts both a token AND a duration, allowing it to skip frames and achieve 2-3x faster decoding.

#### 1.1 Preprocessing: Mel Spectrogram

Raw 16kHz mono audio is converted to a 128-bin mel spectrogram before entering the encoder. Parameters:

| Parameter | Value |
|-----------|-------|
| Sample rate | 16,000 Hz |
| Mel bins | **128** (not 80 — this is important) |
| FFT size | 512 |
| Window size | 0.025s (400 samples) |
| Hop length | 0.01s (160 samples) |
| Window type | Hann |
| Dither | 1e-5 |
| Normalization | per_feature (zero-mean, unit-variance per bin) |

The 128 mel bins is confirmed by [sherpa-onnx export metadata](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/nemo/parakeet-tdt-0.6b-v2/export_onnx.py) (`feat_dim: 128`) and by [NeMo issue #14884](https://github.com/NVIDIA-NeMo/NeMo/issues/14884) where the error message explicitly shows the encoder expects `(batch, 128, n_frame)`.

#### 1.2 FastConformer Encoder

The encoder is a FastConformer XL — 24 Conformer blocks with 8x convolutional downsampling. For a 10-second clip (1000 mel frames), the output is 125 encoder frames of dimension 1024.

**Encoder configuration:**

| Parameter | Value |
|-----------|-------|
| Hidden dimension (d_model) | 1024 |
| Layers | 24 |
| Attention heads | 8 (head dim = 128) |
| FF intermediate size | 4096 (4x expansion) |
| Conv kernel size | 9 |
| Subsampling factor | 8x |
| Subsampling type | depthwise-separable strided conv (`dw_striding`) |
| Subsampling channels | 256 |
| Attention type | relative positional (Transformer-XL style) |
| Activation | SiLU |

The 8x downsampling uses three depthwise-separable conv layers with stride 2 each (2x -> 4x -> 8x). This is one of FastConformer's key contributions vs. standard Conformer — more aggressive downsampling reduces the sequence length early, saving compute in the attention layers.

Each Conformer block has the classic "macaron" structure:
1. **Feed-Forward 1** (half-step): LayerNorm -> Linear(1024->4096) -> SiLU -> Dropout -> Linear(4096->1024) -> Dropout -> 0.5x residual
2. **Multi-Head Self-Attention**: LayerNorm -> RelPos MHSA (8 heads) -> Dropout -> residual
3. **Convolution Module**: LayerNorm -> Pointwise Conv(1024->2048) -> GLU -> Depthwise Conv(kernel=9, groups=1024) -> BatchNorm -> SiLU -> Pointwise Conv(1024->1024) -> Dropout -> residual
4. **Feed-Forward 2** (half-step): same as FF1
5. **Final LayerNorm**

The relative positional attention is Transformer-XL style (not RoPE). This computes content-based and position-based attention scores, requiring position embeddings up to `pos_emb_max_len=5000` frames (~6.7 minutes of audio after 8x downsampling, or ~24 minutes of raw audio).

#### 1.3 TDT Decoder (Prediction Network)

The decoder is a lightweight LSTM that processes previously emitted tokens:

| Parameter | Value |
|-----------|-------|
| Type | 2-layer LSTM |
| Hidden size | 640 |
| Input | token embeddings (vocab_size -> 640) |
| Output | 640-dim hidden state |
| State | (h, c) each of shape (2, batch, 640) |

#### 1.4 Joint Network

Combines encoder and decoder outputs to produce token + duration predictions:

| Parameter | Value |
|-----------|-------|
| Encoder projection | Linear(1024 -> 640) |
| Decoder projection | Linear(640 -> 640) |
| Combination | addition + ReLU |
| Output | Linear(640 -> 1030) |

The 1030 output values are: 1024 BPE token logits + 1 blank token logit + 5 duration logits (for durations {0, 1, 2, 3, 4}).

#### 1.5 TDT Decoding Algorithm

TDT's key innovation over standard RNN-T: the model predicts both **what token to emit** and **how many frames to skip** at each step.

Standard RNN-T:
- Predicts token or blank at each frame
- Blank = advance 1 frame, emit nothing
- Non-blank = emit token, stay at same frame
- Results in many blank predictions, O(T) joiner calls

TDT:
- Predicts token distribution AND duration distribution independently
- Blank with duration d = skip d frames, emit nothing
- Non-blank with duration d = emit token, skip d frames
- Can skip large chunks of silence/repetitive audio in one step
- Achieves 2-3x fewer joiner calls than standard RNN-T

Greedy decoding pseudocode:
```
t = 0
tokens = []
decoder_state = zeros  # LSTM h,c
decoder_out = run_decoder(blank_token, decoder_state)

while t < T:
    encoder_frame = encoder_output[:, :, t]
    logits = run_joiner(encoder_frame, decoder_out)

    token_logits = logits[:1025]    # vocab + blank
    duration_logits = logits[1025:] # 5 duration values

    token_id = argmax(token_logits)
    skip = argmax(duration_logits)
    if skip == 0: skip = 1  # prevent infinite loop

    if token_id != blank:
        tokens.append(token_id)
        decoder_out = run_decoder(token_id, decoder_state)

    t += skip

return bpe_decode(tokens)
```

#### 1.6 ONNX Export Structure

When exported to ONNX, the model splits into three files:

| File | Size (INT8) | Inputs | Outputs |
|------|-------------|--------|---------|
| encoder.onnx | ~622 MB | `audio_signal` float32 [B, 128, T], `length` int64 [B] | `encoder_output` [B, 1024, T/8], `encoded_lengths` [B] |
| decoder.onnx | ~6.9 MB | `targets` int32 [B, 1], `states_0/1` float32 [2, B, 640] | `decoder_output` [B, 640, 1], `states_0/1_next` |
| joiner.onnx | ~1.7 MB | `encoder_output` [B, 1024, 1], `decoder_output` [B, 640, 1] | `logits` [B, 1, 1, 1030] |

The preprocessor (mel spectrogram) and TDT decoding logic are NOT in the ONNX — they must be reimplemented in whatever language/framework you use.

#### 1.7 Key Papers

- **TDT**: Xu et al., "[Efficient Sequence Transduction by Jointly Predicting Tokens and Durations](https://arxiv.org/abs/2304.06795)," ICML 2023
- **FastConformer**: Rekesh et al., "[Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition](https://arxiv.org/abs/2305.05084)," 2023
- **Conformer**: Gulati et al., "[Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100)," 2020
- **Parakeet V3/Canary**: "[Canary-1B-v2 & Parakeet-TDT-0.6B-v3](https://arxiv.org/html/2509.14128v2)," 2025

---

### 2. Existing Implementations

Before building from scratch, we surveyed every existing project that runs Parakeet without Python.

#### 2.1 parakeet.cpp (Frikallo) — Pure C++, Custom Tensor Library

**Repo:** [github.com/Frikallo/parakeet.cpp](https://github.com/Frikallo/parakeet.cpp)

From-scratch C++ implementation without ONNX Runtime — uses [Axiom](https://github.com/Frikallo/axiom), a custom lightweight tensor library with Metal and CUDA backends.

- Supports TDT 600M, CTC 110M, EOU 120M, Nemotron 600M, Sortformer 117M
- All models: 16kHz WAV -> 80-bin mel spectrogram -> FastConformer -> decode
- Performance: ~27ms encoder for 10s audio on Apple M3 GPU (RTF ~0.003)
- 19 commits, MIT license, active development
- **Primary target is Apple Silicon (Metal)**. CUDA backend is work-in-progress.
- Model weights converted from NeMo `.nemo` to safetensors
- Discussed on [Hacker News](https://news.ycombinator.com/item?id=47176239)

**Key insight:** The author chose to build their own tensor library rather than use GGML, because GGML's convolution support was inadequate for FastConformer. This tells us something about GGML's limitations for this architecture.

#### 2.2 sherpa-onnx (k2-fsa) — Production C++ with ONNX Runtime

**Repo:** [github.com/k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)

The most mature option. 10.5k stars, 1.2k forks, 1687 commits. C++ core with bindings for 12 languages.

- Explicitly supports Parakeet TDT 0.6B V2 and V3 (INT8 quantized)
- Pre-converted models: `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8`
- ONNX model files: encoder (~622MB), decoder (~8.6MB), joiner (~1.7MB), tokens.txt
- TDT decoding implemented in C++: joint output [B, T, vocab+1+5], predicts token + duration
- Platforms: Linux, Windows, macOS, Android, iOS, Raspberry Pi, RISC-V, various NPUs
- C++ API: `OfflineRecognizer` with `OfflineTransducerModelConfig`
- Pre-built Android APKs, Flutter apps, WebSocket server, HuggingFace demos
- **Limitation:** Parakeet TDT runs offline (non-streaming) only. Uses ONNX Runtime (not a fully standalone binary).

#### 2.3 parakeet-rs — Rust + ONNX Runtime

**Repo:** [github.com/altunenes/parakeet-rs](https://github.com/altunenes/parakeet-rs)

Rust wrapper around ONNX Runtime via the `ort` crate.

- Supports CTC, TDT (25 languages), EOU (streaming), Nemotron, Sortformer
- Execution providers: CUDA, TensorRT, WebGPU, DirectML, MiGraphX, auto-fallback to CPU
- 222 commits, 187 stars, MIT/Apache-2.0 dual license
- Active development (latest v0.3.3, Feb 2026)

#### 2.4 parakeet (Go) — Single Binary Server

**Repo:** [github.com/achetronic/parakeet](https://github.com/achetronic/parakeet)

Go binary with OpenAI Whisper-compatible REST API. Runs Parakeet via ONNX (INT8, ~670MB, ~2GB RAM). CPU only.

#### 2.5 parakeet.cpp (jason-ni) — GGML-based Attempt (Paused)

**Repo:** [github.com/jason-ni/parakeet.cpp](https://github.com/jason-ni/parakeet.cpp)

Attempted GGML-based implementation. Encoder verified but performance was poor (~0.3-1.0s per inference vs 27ms in Frikallo's axiom version). Project appears paused. Found bugs in `ggml_conv_2d_dw` that needed upstream PRs.

#### 2.6 NVIDIA's Own Deployment Paths

NVIDIA does NOT provide a standalone C++ binary for Parakeet. Their deployment story is:
- **Riva/NIM**: Containerized gRPC service (Triton under the hood). Not a standalone binary.
- **NeMo export**: Produces ONNX files, but preprocessor and decoding must be reimplemented externally.
- **NeMo trt_compile()**: TensorRT lazy compilation within PyTorch. Still Python.
- [C++ Riva clients](https://github.com/nvidia-riva/cpp-clients) exist but are gRPC stubs, not inference engines.

---

### 3. Framework Analysis

#### 3.1 GGML

GGML is the tensor library behind whisper.cpp and llama.cpp. It has ~95 op types with CPU, CUDA, Metal, Vulkan backends.

**What works for FastConformer:**
- Conv2D (via IM2COL + MUL_MAT): available on all backends
- LayerNorm, RMSNorm, Softmax, GELU, MulMat: all available
- Flash attention: partially supported

**What's missing or broken:**
- **Relative positional encoding (Transformer-XL style)**: GGML has RoPE (`ggml_rope`), but FastConformer uses a completely different attention mechanism. Would need to be built from basic matrix ops (~200-300 lines of careful tensor manipulation).
- **Depthwise 1D convolution**: `ggml_conv_1d_dw` was recently added but CUDA backend support is uncertain. The jason-ni attempt found bugs in `ggml_conv_2d_dw`.
- **Grouped convolution**: No `groups` parameter on conv ops. Depthwise is a special case (groups=channels) but arbitrary grouping is unsupported ([issue #833](https://github.com/ggml-org/ggml/issues/833)).
- **LSTM**: No native LSTM op — would need manual implementation from primitives.
- **1D pooling**: Not supported on any backend.

**Performance vs TensorRT:** [TensorRT-LLM is 30-70% faster than llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/7043) on the same GPU for LLM workloads. The gap comes from TensorRT's layer fusion, GPU-specific kernel compilation, and mixed-precision optimization. For convolution-heavy models like FastConformer, the gap would be larger since GGML decomposes convolutions into IM2COL + MUL_MAT rather than using fused kernels.

**Verdict:** Not viable. Missing critical ops, poor conv performance on CUDA, and the one project that tried it (jason-ni/parakeet.cpp) achieved poor results and was abandoned.

#### 3.2 ONNX Runtime C++ API

The pragmatic choice. ONNX Runtime's C++ API has essentially identical performance to the Python wrapper because the actual GPU compute happens in the same C++ backend. When configured with the TensorRT execution provider, it should match our current ~874x RTFx (long-audio baseline).

- **Single binary?** Partial. ONNX Runtime core can be built as a static lib, but TensorRT and CUDA execution providers are separate shared libraries. NVIDIA's CUDA/cuDNN/TensorRT libs can't be statically linked. Total deployment footprint with TRT: ~2.6 GB of shared libs.
- **Ease:** Low effort. sherpa-onnx already does exactly this.
- **Performance:** Matches Python wrapper. Configuration gotchas exist but are well-documented.

#### 3.3 TensorRT C++ API Directly

Maximum performance, maximum complexity. You'd compile ONNX models to TensorRT engines (GPU-architecture-specific), then write C++ for engine deserialization, memory management, and inference.

- **Single binary?** No. TensorRT [does not support static linking](https://github.com/NVIDIA/TensorRT/issues/4116). Runtime libraries are ~600-800 MB.
- **Performance:** The best achievable. NVIDIA's benchmark shows RTFx >3000 at batch 128 with FP8. At batch 1, still the fastest option.
- **Ease:** Hard. Must handle dynamic shapes, GPU-specific engine files, implement preprocessing with cuFFT, implement TDT decoding in C++.
- **Engines are GPU-specific:** Must rebuild for each GPU family (Turing, Ampere, Ada, Hopper...).

#### 3.4 Candle (Rust, HuggingFace)

HuggingFace's Rust ML framework. Has Whisper, LLaMA, Stable Diffusion implementations, but NO FastConformer or Conformer. You'd need to port the entire architecture from scratch.

- **Binary size:** Excellent — single-digit MB (plus CUDA shared libs).
- **Performance:** Moderate. No layer fusion or graph optimization like TensorRT. Individual ops are efficient but no cross-layer optimization.
- **Ease:** Very hard. Weeks to months of porting work, then weight loading from safetensors/ONNX.

#### 3.5 Burn (Rust)

Has an [ONNX import capability](https://github.com/tracel-ai/burn-onnx) that converts ONNX models to native Rust code. Promising but operator coverage is limited and actively evolving. Worth a quick test: try importing the Parakeet ONNX models with burn-onnx and see which ops fail.

CUDA backend achieved 97% of PyTorch performance on Phi3 benchmarks.

#### 3.6 CTranslate2

Does NOT support Conformer or Transducer architectures. Only standard Transformer encoder-decoder (T5, BART, Whisper), decoder-only (LLaMA, GPT), and encoder-only (BERT). Not viable.

#### 3.7 Apache TVM

TVM can theoretically compile any ONNX model via its Relay frontend, applying optimization passes and generating GPU code. Mixed performance vs TensorRT — [2025 Jetson benchmarks](https://www.mdpi.com/2079-9292/14/15/2977) show competitive results on some transformer architectures. But the compilation pipeline is complex (Python-based, requires hours of auto-tuning), and there's no existing FastConformer support.

#### 3.8 Custom CUDA Kernels

Maximum possible performance, but enormous engineering effort (person-months). You'd essentially be reimplementing what TensorRT already does. Not practical unless you have specific requirements no framework meets.

---

### 4. Comparison Matrix

| Approach | Python-Free? | TDT Support? | CUDA Perf? | True Single Binary? | Maturity | Effort |
|----------|:---:|:---:|:---:|:---:|:---:|:---:|
| **parakeet.cpp (Frikallo)** | Yes | Yes | WIP | Yes | Early | Fork + CUDA work |
| **sherpa-onnx** | Yes | Yes | Via ONNX RT | No (shared libs) | Production | Low (exists) |
| **parakeet-rs** | Yes | Yes | TRT/CUDA | No (shared libs) | Active | Low (exists) |
| **ONNX RT C++ (custom)** | Yes | Implement | TRT EP | No (shared libs) | High | Medium |
| **TensorRT C++ direct** | Yes | Implement | Maximum | No (shared libs) | High | High |
| **GGML** | Yes | Missing ops | Poor | Yes | N/A | Not viable |
| **Candle (Rust)** | Yes | Rewrite all | Moderate | Yes* | Medium | Very High |
| **Burn (Rust)** | Yes | Untested | Moderate | Yes* | Medium | High |
| **TVM** | Yes | Untested | Competitive | Partial | Medium | High |
| **Custom CUDA** | Yes | Implement | Maximum | Yes* | N/A | Extreme |

*CUDA shared libs still required at runtime — no CUDA solution can be truly statically linked.

Nobody had built a production-ready, single-binary, GPU-accelerated Parakeet executable for Linux. parakeet.cpp (Frikallo) is the closest architecturally but targets Apple Metal. sherpa-onnx is the most mature but depends on ONNX Runtime shared libs.

---

### 5. Sources

#### Model Architecture
- [nvidia/parakeet-tdt-0.6b-v2 HuggingFace](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
- [HuggingFace Transformers Parakeet docs](https://huggingface.co/docs/transformers/model_doc/parakeet)
- [NeMo FastConformer TDT config YAML](https://github.com/NVIDIA-NeMo/NeMo/blob/main/examples/asr/conf/fastconformer/hybrid_transducer_ctc/fastconformer_hybrid_tdt_ctc_bpe.yaml)
- [sherpa-onnx export script (confirms 128 mel bins)](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/nemo/parakeet-tdt-0.6b-v2/export_onnx.py)
- [NeMo issue #14884 (128 mel bins confirmation)](https://github.com/NVIDIA-NeMo/NeMo/issues/14884)
- [QED42 architecture deep dive](https://www.qed42.com/insights/nvidia-parakeet-tdt-0-6b-v2-a-deep-dive-into-state-of-the-art-speech-recognition-architecture)
- [DeepWiki: parakeet-mlx RNN-T components](https://deepwiki.com/senstella/parakeet-mlx/5.3-ctc-and-tdt-components)
- [istupakov/parakeet-tdt-0.6b-v2-onnx](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx)

#### Papers
- [TDT paper (arXiv:2304.06795)](https://arxiv.org/abs/2304.06795)
- [FastConformer paper (arXiv:2305.05084)](https://arxiv.org/abs/2305.05084)
- [Conformer paper (arXiv:2005.08100)](https://arxiv.org/abs/2005.08100)
- [Canary/Parakeet V3 paper (arXiv:2509.14128)](https://arxiv.org/html/2509.14128v2)

#### Existing Implementations
- [parakeet.cpp — Frikallo (C++/Axiom)](https://github.com/Frikallo/parakeet.cpp)
- [parakeet.cpp HN discussion](https://news.ycombinator.com/item?id=47176239)
- [Axiom tensor library](https://github.com/Frikallo/axiom)
- [sherpa-onnx (k2-fsa)](https://github.com/k2-fsa/sherpa-onnx)
- [sherpa-onnx NeMo transducer models](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html)
- [parakeet-rs (Rust)](https://github.com/altunenes/parakeet-rs)
- [parakeet (Go server)](https://github.com/achetronic/parakeet)
- [jason-ni/parakeet.cpp (GGML, paused)](https://github.com/jason-ni/parakeet.cpp)
- [parakeet-mlx (Apple MLX)](https://github.com/senstella/parakeet-mlx)

#### Frameworks
- [GGML ops support matrix](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md)
- [GGML depthwise conv issue #833](https://github.com/ggml-org/ggml/issues/833)
- [whisper.cpp architecture (DeepWiki)](https://deepwiki.com/ggml-org/whisper.cpp/2-architecture)
- [whisper.cpp Parakeet feature request #3118](https://github.com/ggml-org/whisper.cpp/issues/3118)
- [TensorRT-LLM vs llama.cpp performance](https://github.com/ggml-org/llama.cpp/discussions/7043)
- [ONNX Runtime TensorRT EP docs](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)
- [ONNX Runtime static build discussion](https://github.com/microsoft/onnxruntime/discussions/16799)
- [TensorRT static linking request (unresolved)](https://github.com/NVIDIA/TensorRT/issues/4116)
- [TensorRT C++ API docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html)
- [candle (HuggingFace Rust)](https://github.com/huggingface/candle)
- [burn (Rust)](https://github.com/tracel-ai/burn)
- [burn-onnx](https://github.com/tracel-ai/burn-onnx)
- [CTranslate2](https://github.com/OpenNMT/CTranslate2)
- [TVM vs TensorRT benchmarks 2025](https://www.mdpi.com/2079-9292/14/15/2977)

#### NVIDIA Deployment
- [NeMo export docs](https://docs.nvidia.com/nemo-framework/user-guide/24.09/nemotoolkit/core/export.html)
- [NeMo Export-Deploy library](https://github.com/NVIDIA-NeMo/Export-Deploy)
- [NVIDIA Riva ASR](https://docs.nvidia.com/nim/riva/asr/latest/getting-started.html)
- [Riva C++ clients](https://github.com/nvidia-riva/cpp-clients)
- [NVIDIA Parakeet TDT performance blog](https://developer.nvidia.com/blog/turbocharge-asr-accuracy-and-speed-with-nvidia-nemo-parakeet-tdt/)
- [Conformer CTC TensorRT export issue #8708](https://github.com/NVIDIA-NeMo/NeMo/issues/8708)

#### Benchmarks
- [Northflank STT benchmarks 2026](https://northflank.com/blog/best-open-source-speech-to-text-stt-model-in-2026-benchmarks)
- [NVIDIA Speech AI performance blog](https://developer.nvidia.com/blog/nvidia-speech-ai-models-deliver-industry-leading-accuracy-and-performance/)

---

## Implementation Log

### Step 1: TRT Headers and Project Setup

Downloaded TensorRT 10.15 C++ headers from the [NVIDIA/TensorRT GitHub repo](https://github.com/NVIDIA/TensorRT/tree/v10.15) (tag matching pip TRT 10.15.1) into `third_party/tensorrt/`. The pip `tensorrt-cu12` package has `.so` libs but no headers — and there's no `-dev` pip package for this version.

Linking required pointing directly at `libnvinfer.so.10` (no `.so` symlink exists in the pip package):
```makefile
LDFLAGS = ... $(TRT_LIBS)/libnvinfer.so.10 -Wl,-rpath,$(TRT_LIBS)
```

### Step 2: Engine Building

The ORT-cached TRT engines (from `~/.cache/parakeet-trt-cache/`) are internal subgraph engines built by ONNX Runtime's TRT EP. They have different I/O contracts than the full ONNX models and can't be used standalone.

Built proper engines from the ONNX models using TensorRT's Python builder API:
- Encoder: FP16, dynamic shapes `audio_signal: min=(1,128,5) opt=(1,128,2000) max=(1,128,12000)`
- Decoder+Joint: FP16, dynamic shapes for all inputs
- Preprocessor: FP32 (not used — see below)

Key gotcha: for ONNX models with external weights (encoder-model.onnx + encoder-model.onnx.data), the parser needs the file path to resolve relative weight paths: `parser.parse(data, path=onnx_path)`.

### Step 3: The TRT STFT Bug

The TRT preprocessor engine produces **wrong mel spectrogram values** (max diff 4.57 vs ORT reference). Root cause: TensorRT's STFT operator implementation diverges from ONNX Runtime's.

When ORT uses the TRT EP, it partitions the graph: STFT runs on CPU/CUDA while only the other ops (pre-emphasis, mel filterbank, normalization) run on TRT. A standalone TRT engine tries to run STFT on GPU using TRT's native implementation, which produces incorrect results.

Verified: ORT preprocessor features + TRT encoder + TRT decoder = correct transcription. TRT preprocessor features + TRT encoder + TRT decoder = garbage (all blanks).

**Solution:** Implemented mel spectrogram computation in C++ on CPU:
- Pre-emphasis (alpha=0.97)
- Hann windowing (N_FFT=512)
- Radix-2 Cooley-Tukey FFT (512-point)
- Power spectrum
- Mel filterbank (257x128, weights extracted from nemo128.onnx)
- Log + per-channel normalization (zero-mean, unit-variance)

Verified: C++ mel output matches ORT to 6 decimal places.

### Step 4: The n_frames vs n_valid Bug

With the CPU mel spectrogram working, most files transcribed correctly — but 7 out of 40 librispeech utterances produced **empty output** (all-blank decoder predictions).

The mel spectrogram was confirmed correct for these files too. The bug was in what we fed to the encoder:
- C++ fed `n_frames` (total mel frames including padding) to the encoder
- Python fed `n_valid` (= num_samples / hop_length) — the actual valid frame count

For a 3.2s file: `n_frames=321` but `n_valid=320`. The extra zero-padded frame at the end, when processed by the FP16 encoder, caused subtle differences in the encoder output that tipped the decoder toward all-blank predictions.

**Fix:** Changed encoder input shape from `[1, 128, n_frames]` to `[1, 128, n_valid]`, and only output `n_valid` frames from the mel computation.

### Step 5: Current Results

```
C++ (paraketto):
  librispeech: WER=1.81% (40 utts, 276s audio, 0 empty)
  long-audio:  RTFx=383x (92s audio, 239ms inference)
```

**Accuracy:** Librispeech WER matches Python exactly at 1.81%.

**Speed (initial):** Long-audio RTFx was 383x vs Python's 848x. The gap was from the CPU mel spectrogram doing a dense 257×128 matrix multiply per frame.

### Step 6: Sparse Mel Filterbank Optimization

The mel filterbank matrix is 98.5% sparse — each frequency bin maps to at most 2 mel bins. The dense matrix multiply was doing 32,896 multiply-adds per frame when only ~504 were nonzero. Precomputing a sparse representation (per-frequency list of mel bin + weight) reduced the mel time from 178.6ms → 45ms (4x speedup). Combined with precomputed bit-reversal tables for the FFT, the mel dropped to 42.9ms.

### Current Results (after optimization)

Long-audio RTFx: 918x (92s audio, 99.7ms: mel=42.9 enc=30.6 dec=26.2). C++ is now **faster than Python** on long-audio throughput (918x vs 848x RTFx), despite doing the mel spectrogram on CPU instead of GPU.

### Step 7: cuFFT Batched FFT

Replaced the hand-rolled radix-2 Cooley-Tukey FFT with cuFFT's batched R2C transform. No custom CUDA kernels needed — cuFFT is a host-side library callable from regular C++ (just link `-lcufft`).

The flow: CPU pre-emphasis and windowing → upload windowed frames to GPU → `cufftPlanMany` + `cufftExecR2C` → download complex output → CPU power spectrum, sparse mel, log, normalize.

Long-audio mel time: 42.9ms → 28.4ms (1.5x faster). Total RTFx: 918x → **836x**.

### Results After Step 7

Benchmarked on RTX 5070 Ti (compute 12.0). Note: long-audio WER was not measured here — this was before the WER bug was discovered (see Step 14).

```
C++ (paraketto):
  librispeech: WER=1.81% RTFx=620x (40 utts, 276s audio)
  earnings22:  WER=16.48% RTFx=643x (40 utts, 253s audio)
  long-audio:  RTFx=836x (92s audio, 110ms)

Python (parakeet_trt.py via onnx-asr):
  librispeech: WER=1.81% RTFx=436x (40 utts, 276s audio)
  earnings22:  WER=16.48% RTFx=458x (40 utts, 253s audio)
  long-audio:  RTFx=672x (92s audio, 136ms)
```

WER matches Python exactly on both datasets. The C++ binary is **~24% faster** on long-audio and **~40% faster** on short utterances (no Python/ORT overhead per file). Non-16kHz audio is resampled at load time (24kHz→16kHz via FIR low-pass + linear interpolation; other sample rates are rejected).

### Architecture

```
src/paraketto.cpp    # ~1150 lines, single file (includes HTTP server)
engines/
  encoder.engine     # 1.2 GB, FP16
  decoder_joint.engine  # 18 MB, FP16
Makefile
```

Vocab, Hann window, and mel filterbank weights are embedded directly in the source (no external data files). Pipeline: WAV → CPU mel spectrogram (cuFFT) → GPU TRT encoder → GPU TRT decoder (greedy TDT loop) → BPE detokenize → text

### Step 8: Startup Time Optimization

The binary was taking ~880ms (warm cache) to ~1.6s (cold cache) to produce its first output. Profiling showed the encoder engine load dominated at 96% of startup time. We tried eight optimizations:

**Baseline measurements:**
```
warm: 883ms total (enc=846 dec=13 mel+stream=4 bufs=0, warmup=17)
cold: 1567ms total (enc=1453 dec=22 mel+stream=56 bufs=0, warmup=34)
```

#### What worked

**mmap with MAP_POPULATE (the big win).** Replaced `std::ifstream` + `std::vector<char>` with `mmap(MAP_PRIVATE | MAP_POPULATE)` + `madvise(MADV_SEQUENTIAL)`. The old path heap-allocated 1.2GB, did a sequential `ifstream::read` copy into it, then TRT traversed the buffer again — three memory passes over 1.2GB. With mmap, TRT reads directly from the kernel page cache: zero copy, no heap allocation. Warm encoder load dropped from 846ms to 308ms (**-63%**).

**Parallel engine loading.** Moved decoder_joint loading to a background `std::thread` so it overlaps with the encoder load. The decoder is only 18MB / ~6ms warm, so warm-cache benefit is negligible. But on cold cache the decoder's disk I/O overlaps with the encoder's, saving ~100ms.

#### What helped marginally

- **Early `cudaFree(0)`** — forces CUDA driver init (~106ms) before engine loading. Didn't reduce total time but made the cost visible.
- **Pre-create cuFFT plan** — ~1ms saved from warmup.
- **WAV readahead with `posix_fadvise`** — zero-cost hint for the kernel to pre-cache the first WAV file.
- **Reuse warmup WAV data** — the first file was read and transcribed twice. Now `std::move`s the warmup data into the processing loop.

#### What didn't help

- **`-O3 -march=native -flto`** — startup is I/O-bound, not CPU-bound. Kept the flags for inference runtime.
- **Pooling GPU allocations** — 11 `cudaMalloc` calls already took <0.5ms. Not worth the complexity.

#### Final results

```
warm: 438ms total (cuda_init=106 engines=310 mel+stream=1 bufs=0, warmup=16)
cold: 1129ms total (cuda_init=299 engines=805 mel+stream=7 bufs=0, warmup=17)
```

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Warm startup | 883ms | 438ms | **-445ms (-50%)** |
| Cold startup | 1567ms | 1129ms | **-438ms (-28%)** |
| Encoder load (warm) | 846ms | 308ms | **-538ms (-64%)** |

The remaining 310ms of engine load is TRT deserialization — internal to TensorRT, it rebuilds GPU kernel launch parameters from the serialized plan. The 106ms CUDA driver init is a per-process cost. These are the floor without moving to a persistent server process or using TRT's `ITimingCache`.

### Step 9: HTTP Server Mode

Startup takes ~584ms, so spawning a process per request is unacceptable. Added a persistent HTTP server using [cpp-httplib](https://github.com/yhirose/cpp-httplib) (header-only, same as llama.cpp). ~100 lines: `GET /health`, `POST /transcribe` (multipart upload), `std::mutex` around GPU access, `--server [[host]:port]`. Drop-in replacement for our Python stt-server.

**Startup banner:**
```
model:     parakeet-tdt-0.6b-v2
engines:   engines (encoder 1185 MB, decoder 17 MB)
device:    NVIDIA GeForce RTX 5070 Ti (compute 12.0, 15842 MB VRAM, 13967 MB free)
startup:   584 ms (cuda_init=198 engines=368 warmup=17)
endpoints: GET /health | POST /transcribe

listening on http://localhost:8080
```

**Request logging:**
```
18:33:12  POST /transcribe  200
         audio=3.5s  inference=9ms  RTFx=398x  "Concord returned to its place amidst the tents."
```

The benchmark was rewritten to use the server endpoint — inference timing from the JSON response instead of regex-matching stderr. Fixed an off-by-one where the `init:` log line skewed per-dataset RTFx numbers.

### Step 10: Replacing TensorRT — Phase 1 (Weight Export + Loading)

Goal: eliminate the ~800MB libnvinfer.so and ~1.2GB GPU-specific engine files. Replace with cuBLAS + custom CUDA kernels.

#### Challenge 1: Anonymous ONNX Tensor Names

The ONNX models from `istupakov/parakeet-tdt-0.6b-v2-onnx` use anonymous names for most weight matrices. Instead of `layers.0.fc1.weight`, the weights feeding MatMul/Conv/LSTM ops get auto-generated names like `onnx::MatMul_6382`, `onnx::Conv_6310`, `onnx::LSTM_205`. This is standard for PyTorch's ONNX exporter — `nn.Module` parameters get proper names, but functional op inputs don't.

**Solution:** Walk the ONNX graph topology. Each node's output name contains the full architectural path (e.g. `/layers.0/feed_forward1/linear1/MatMul_output_0`). The `resolve_names()` function in `export_weights.py` traces which initializer feeds which node, extracts the semantic path from the output name, and reconstructs proper names for all op types.

#### Challenge 2: Multi-Layer LSTM Name Collision

Two LSTM nodes share the same base path, differing only by a `_1` suffix in their output names (`LSTM_output_0` vs `LSTM_1_output_0`). Initial name resolution stripped the suffix uniformly, so layer 1 silently overwrote layer 0.

**Solution:** Detect `LSTM_N_output_0` pattern and append the layer index. Layer 0 → `decoder.dec_rnn.lstm.*`, layer 1 → `decoder.dec_rnn.lstm.1.*`.

#### Challenge 3: Model Architecture Differs from Plan

The original plan assumed packed QKV [1024→3072], 3 subsampling layers with batch norm, and separate LSTM biases. The actual ONNX model has:

- **Separate Q, K, V, pos projections** (4 × [1024, 1024], not packed)
- **5 conv layers** in subsampling (indices 0,2,3,5,6), no batch norm
- **No batch norm** in conformer conv module
- **No biases** on FF linear layers
- **ONNX LSTM format** — combined bias [1, 8×H]
- A **`linear_pos` projection** for relative positional encoding (4th attention projection)

**Solution:** Rewrote Weights struct and name mappings based on actual ONNX inspection.

#### Results

- **625 tensors** exported (612 encoder + 13 decoder), all verified round-trip
- **paraketto-fp16.bin**: 1,236 MB FP16 — GPU-agnostic, works on any CUDA device
- **Weight loading**: 123ms (vs ~333ms TRT engine deserialization) — **2.7× faster**
- **Dual backend**: `--backend trt` (default, unchanged) and `--backend cuda` (loads weights, inference stub)
- TRT path completely unaffected — same binary, same behavior

```
$ ./paraketto --backend cuda --weights paraketto-fp16.bin data/librispeech/6930-75918-0000.wav
weights: 625 tensors, 1178.4 MB GPU
  all key weights mapped successfully
init: 202ms (weights=123 mel+stream=79 bufs=0)
```

### Step 11: Replacing TensorRT — Phase 2 (CUDA Encoder + Decoder)

Full CUDA implementation of the FastConformer encoder (24 blocks), LSTM decoder, and TDT joint network using cuBLAS GEMMs and custom CUDA kernels. No TensorRT, no cuDNN.

#### Custom CUDA Kernels Written

19 kernels in `kernels.cu` (~750 lines):
- **LayerNorm** (with optional residual+scale fusion)
- **SiLU / GLU** (vectorized half2)
- **Softmax** (numerically stable: FP32 accumulation, max subtraction)
- **Depthwise Conv1D k=9** (shared memory tiling)
- **Conv2D** (general, supports groups for depthwise)
- **LSTM cell** (fused gate computation, ONNX iofc gate order)
- **Attention helpers**: pos_bias add, relative position skew, score scaling
- **Data movement**: transpose, reshape, embedding gather, bias add, residual add, cast

#### Bug 1: cuBLAS GEMM Convention Mismatch

**Symptom:** Output was "was was was was..." (garbage repetition).

**Root cause:** cuBLAS assumes column-major but our data is row-major. The initial GEMM helper used `CUBLAS_OP_T` on W, effectively double-transposing ONNX MatMul weights (which are already stored as [K, N]). For row-major `Y[m,n] = X[m,k] @ W[k,n]`, the correct cuBLAS call is `cublasHgemm(OP_N, OP_N, n, m, k, W, n, X, k, Y, n)`. Getting the row-major/column-major mapping right took an embarrassing number of attempts.

**Solution:** Created two GEMM helpers:
- `gemm_nn`: `Y = X @ W` — for ONNX MatMul weights [k, n]
- `gemm_nt`: `Y = X @ W^T` — for Conv/PyTorch weights [n, k]

#### Bug 2: LSTM State Unconditionally Updated

**Symptom:** Output was "L M" (very short, only 2 tokens).

**Root cause:** In TDT/RNN-T, the prediction network LSTM should only advance its state when a non-blank token is emitted. The initial implementation used `std::swap(lstm_h, lstm_h_new)` inside `decode_step()`, which permanently modified LSTM state even for blank predictions.

**Solution:** Added separate `lstm_h_out[2]` and `lstm_c_out[2]` "staging" buffers. `decode_step()` writes new state to these without modifying the current state. A separate `decoder_commit()` method swaps the buffers, called only when `token != BLANK_ID`.

#### Bug 3: Attention Head Layout Mismatch

**Symptom:** Output was "Robin Carter." (real English but completely wrong).

**Root cause:** Q, K, V projections produce [T, 1024] = [T, 8, 128] in memory. The batched GEMM and pos_bias kernels expect [8, T, 128] layout. Element (h, t, d) in [8, T, 128] is at offset `h*T*128 + t*128 + d`, but in [T, 8, 128] it's at `t*1024 + h*128 + d` — different memory locations.

**Solution:** Added `transpose_0213_fp16` kernel that transposes [A, B, C] → [B, A, C]. The MHSA section now explicitly transposes Q, K, V, and pos_proj from [T, 8, 128] → [8, T, 128] before attention, and transposes attn_out back after the weighted sum.

#### Bug 4: Mel Spectrogram Layout (The Big One)

**Symptom:** Output was "Concorr returned with life amidst the tents." (close but wrong). Encoder output had cosine similarity of only 0.50 with TRT.

**Root cause:** The ONNX model **transposes** the mel input before the first conv2d. The mel spectrogram is `[batch, 128, T_mel]` but the ONNX graph does `Transpose(perm=[0,2,1])` → `[batch, T_mel, 128]` then `Unsqueeze(axis=1)` → `[batch, 1, T_mel, 128]` before the first 2D convolution.

My code was feeding `[1, 128, T_mel]` directly to conv2d (H=128, W=T_mel). The correct input is `[1, T_mel, 128]` (H=T_mel, W=128). This makes H the time dimension and W the frequency dimension. After 3 stride-2 stages:
- Correct: `[256, T/8, 16]` → reshape `[T/8, 4096]` (time is first dim)
- Wrong:   `[256, 16, T/8]` → reshape `[T/8, 4096]` (same shape but completely different values)

The output shapes matched (both 44 frames of 4096 dims), hiding the bug. The numerical values were completely different because the convolutions operate differently when H and W are swapped.

**Debugging approach:** Added encoder output dumps, compared against ONNX Runtime. Full encoder cosine similarity was 0.50 (terrible). Used `MAX_BLOCKS=0` to isolate subsampling output — still 0.77 cosine. Traced the ONNX graph backwards from conv.0 to find the Transpose+Unsqueeze chain.

**Solution:** Transpose mel from [128, T_mel] to [T_mel, 128] before conv2d. Also changed the final reshape kernel from `[C,H,W]→[W,C*H]` to `[C,H,W]→[H,C*W]` to match the new dimension ordering.

Always trace the exact ONNX graph from input to the first compute node. Don't assume the input layout matches the weight shapes — there may be implicit reshapes/transposes.

#### Results

After all four fixes, the CUDA backend produces **identical** transcriptions to TRT on all test files:

```
$ for f in data/librispeech/6930-75918-000{0,1,2,3,4}.wav; do
    echo "$(basename $f):"
    echo "  TRT:  $(./paraketto --backend trt $f 2>/dev/null | tail -1)"
    echo "  CUDA: $(./paraketto --backend cuda --weights paraketto-fp16.bin $f 2>/dev/null | tail -1)"
  done

6930-75918-0000.wav:
  TRT:  Concord returned to its place amidst the tents.
  CUDA: Concord returned to its place amidst the tents.
[... all 5 files match exactly ...]
```

Encoder output cosine similarity: **0.9999** (mean across frames), max abs diff 0.015 (FP16 vs FP32 rounding).

Performance: **416x RTFx** (CUDA) vs **541x RTFx** (TRT). The CUDA backend is ~23% slower than TRT, mainly in the decoder (cuBLAS per-step overhead for small GEMMs vs TRT's fused kernels). The encoder is comparable (3.5ms CUDA vs 4.2ms TRT).

#### Architecture (CUDA backend)

```
src/kernels.cu       # ~800 lines: 19 custom CUDA kernels
src/kernels.h        # kernel declarations
src/conformer.h      # Weights struct + CudaModel struct
src/conformer.cpp    # ~800 lines: weight loading + encoder/decoder forward pass
src/paraketto.cpp    # Pipeline integration, --backend cuda support
paraketto-fp16.bin          # 1.2 GB flat binary (GPU-agnostic, no engine rebuilds)
```

Link dependencies: `cudart`, `cublas`, `cublasLt`, `cufft`, `cudnn`. cuDNN is used only for flash attention (SDPA) in the encoder.

### Step 12: Encoder Kernel Fusion

After Step 11, the CUDA encoder ran 24 operations per conformer block (576 total across 24 blocks): 10 cuBLAS GEMMs + 1 cuDNN SDPA + 13 custom kernels. We investigated reducing kernel launch overhead via fusion.

#### What we tried

**4-step plan:**
1. Fuse `split_transpose_3way` + `add_pos_bias_dual` into one kernel (`split_transpose_qkv_bias`)
2. Eliminate pos_proj transpose via `cublasGemmBatched` with per-head pointer arrays
3. cuDNN matmul+SiLU graphs for FF modules (fuse GEMM + activation)
4. cuDNN matmul+GLU graph for conv PW1 (fuse GEMM + gated activation)

Steps 1+2 are pure kernel launch elimination (2 fewer launches per block = 48 total).
Steps 3+4 use cuDNN frontend graph API to fuse GEMM + pointwise ops.

#### What worked: Steps 1+2 (custom kernel fusion)

**Step 1: `split_transpose_qkv_bias_fp16`** — A new CUDA kernel that reads the fused QKV output `[T, 3D]` once and writes `q_u = Q + bias_u`, `q_v = Q + bias_v`, `K`, `V` directly in `[H, T, head_dim]` layout. Replaces separate `split_transpose_3way` + `add_pos_bias_dual` (2 kernels → 1).

**Step 2: Strided batched GEMM for position scores** — Instead of transposing `pos_proj` from `[2T-1, 8, 128]` to `[8, 2T-1, 128]` then calling `cublasGemmStridedBatched`, we use `cublasGemmBatched` with per-head pointer arrays that read directly from the interleaved layout (`ldb = D_MODEL = 1024`). Eliminates the `transpose_0213` kernel entirely.

#### What didn't work: Steps 3+4 (cuDNN matmul graphs)

cuDNN frontend graph API can fuse `matmul → pointwise(swish)` into one kernel. We tested it for FF1/FF2 (matmul+SiLU) and conv PW1 (matmul+GLU). No performance benefit — cublasLt already selects optimal kernels, and the elementwise ops are bandwidth-bound at near-peak already. Worse: each new sequence length T requires building a new cuDNN graph (~70-90ms). Removed.

#### Benchmark results

Server mode, 81 files (40 librispeech + 41 earnings22), 3 runs after warmup:

```
BASELINE (cuDNN SDPA, pre-fusion):
  Run 1: 81 files, 588.9s audio, 1.001s inf, avg=12.4ms, RTFx=588x
  Run 2: 81 files, 588.9s audio, 1.017s inf, avg=12.6ms, RTFx=579x
  Run 3: 81 files, 588.9s audio, 1.021s inf, avg=12.6ms, RTFx=577x
  Overall: avg=12.5ms, RTFx=581x

OPTIMIZED (+ fused split_qkv_bias + strided batched GEMM):
  Run 1: 81 files, 588.9s audio, 0.973s inf, avg=12.0ms, RTFx=605x
  Run 2: 81 files, 588.9s audio, 0.964s inf, avg=11.9ms, RTFx=611x
  Run 3: 81 files, 588.9s audio, 0.962s inf, avg=11.9ms, RTFx=612x
  Overall: avg=11.9ms, RTFx=609x
```

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| avg inference | 12.5ms | 11.9ms | **-0.6ms (-5%)** |
| RTFx | 581x | 609x | **+5%** |
| Correctness | 81/81 match | 81/81 match | Exact match |

Per block: 24 → 22 ops (eliminated `split_transpose_3way` and `transpose_0213`). Total: 576 → 528 kernel launches.

Custom fused kernels gave a modest but real 5% improvement. cuDNN GEMM+activation graphs provided no benefit — cublasLt is already well-tuned, and the launch overhead savings (~3µs/launch) were offset by cuDNN graph dispatch overhead.

#### Head-to-head: TensorRT vs CUDA backend

Server mode, 81 files (589s audio), RTX 5070 Ti, 5 warmup passes + 3 benchmark runs, isolated:

| Backend | Run 1 | Run 2 | Run 3 | Avg |
|---------|-------|-------|-------|-----|
| **TensorRT** (FP16 engines) | 11.3ms / 642x | 11.4ms / 638x | 11.8ms / 618x | **11.5ms / 633x** |
| **CUDA** (cuBLAS + cuDNN SDPA + custom kernels) | 12.7ms / 572x | 12.6ms / 578x | 12.2ms / 594x | **12.5ms / 581x** |

**CUDA is ~8% slower than TRT** (12.5ms vs 11.5ms). Down from 23% in Step 11, thanks to cuDNN flash attention, cublasLt algorithm caching, and kernel fusion. The remaining ~1ms gap is TRT's Myelin compiler fusing GEMM+residual+LayerNorm chains — not replicable with library calls.

The CUDA backend eliminates ~800MB of TensorRT runtime libraries and GPU-specific engine files, replacing them with a single portable `paraketto-fp16.bin` that works on any CUDA GPU.

### Step 13: Removing cuDNN, Startup Optimization

#### cuDNN SDPA: zero inference benefit

A/B testing: cuDNN flash attention provided **no speed improvement** over the manual path (2 batched GEMMs + fused_score_softmax + transpose). RTFx identical at ~595x, but cuDNN added ~37ms warmup per new sequence length.

Removed all cuDNN code. **Dropped `libcudnn` from link dependencies entirely.**

#### Startup optimizations

Three changes to model init:

1. **Pooled GPU allocation** — Single `cudaMalloc` instead of ~35 individual calls (each ~2-5ms driver overhead). Pointers carved from the pool, 256-byte aligned. Saves ~100ms.

2. **`cudaMemcpy2D` for QKV concatenation** — 73,728 individual `cudaMemcpyAsync` calls → 72 `cudaMemcpy2DAsync` calls (3 per block).

3. **No cuDNN handle** — `cudnnCreate()` cost ~3ms for nothing.

#### Results

| Component | TRT | CUDA (before) | CUDA (after) |
|-----------|-----|---------------|--------------|
| cuda_init | 69ms | 68ms | 67ms |
| load + model init | 305ms | 286ms | 135ms |
| warmup | 16ms | 34ms | 35ms |
| **Total startup** | **~392ms** | **~386ms** | **~238ms** |

**CUDA startup is now 40% faster than TRT** (238ms vs 392ms). TRT's 305ms is dominated by engine deserialization (rebuilding GPU kernel launch parameters from the 1.2GB serialized plan). CUDA's 135ms is weight mmap + single cudaMalloc + 72 strided copies + position encoding generation.

Inference speed unchanged at ~600x RTFx. Link dependencies: `cudart`, `cublas`, `cublasLt`, `cufft` only. No TensorRT, no cuDNN.

### Step 14: The TRT FP16 `encoded_lengths` Off-By-One Bug

After adding a larger benchmark dataset with audio >30s, the TRT C++ backend showed **73.63% WER** on long audio — effectively garbage. Short audio (<30s) was fine. The CUDA backend and the Python ORT baseline both produced correct results (~2% WER) on the same files.

#### The investigation

This was the hardest bug to find because every obvious hypothesis was wrong.

**Dead end 1: FP16 precision.** The initial theory was that FP16 LayerNorm or Softmax in the encoder caused numerical drift on longer sequences. We tried:

- Full FP32 engine → correct (1.93% WER), but 2x larger and slower
- `OBEY_PRECISION_CONSTRAINTS` forcing LayerNorm + Softmax to FP32 → still 73.63%
- `OBEY_PRECISION_CONSTRAINTS` forcing all self-attention layers to FP32 → still 73.63%
- Optimization level 3 (less aggressive fusion) → still 73.63%

The engine sizes were identical (~1243 MB) regardless of how many layers were "forced" to FP32. **`OBEY_PRECISION_CONSTRAINTS` is silently broken in TRT 10.15** — the API is deprecated and has no effect. Every precision-based experiment told us nothing.

**Dead end 2: ORT TRT EP uses CUDA EP fallback.** We thought ORT's Python wrapper worked because it fell back to CUDA EP (FP32) for numerically sensitive ops. We dumped the ORT graph partitioning and found: "All nodes placed on [TensorrtExecutionProvider]. Number of nodes: 1". No CUDA EP fallback at all — the entire encoder runs in TRT, same as our C++ code.

**Dead end 3: Different engine quality.** We tried building an engine from ORT's preprocessed ONNX subgraph (2115 nodes vs 4491 in the original — constants folded, Casts removed). Same 73.63% WER. We even copied ORT's own cached TRT engine to use as our encoder.engine — same 73.63% WER. **The same TRT engine that works in Python ORT produced garbage in our C++ code.** This proved the engine was fine.

**The breakthrough.** Since the engine was identical and encoder outputs were verified to be nearly identical (cosine similarity 0.9999), the bug had to be in how the C++ code *read* the encoder output. We compared `encoded_lengths` (the model's self-reported output length) against the actual tensor shape for different audio lengths:

| Audio | Mel frames | `encoded_lengths` | Actual tensor T' | Mismatch? |
|-------|-----------|-------------------|-------------------|-----------|
| 3.5s  | 350       | 44                | 44                | No        |
| 10.5s | 1050      | 132               | 132               | No        |
| 54.6s | 5462      | **684**           | **683**           | **Yes (+1)** |
| 89.0s | 8908      | **1115**          | **1114**          | **Yes (+1)** |

For certain input lengths, the FP16 TRT engine's `encoded_lengths` output is **off by one** compared to the actual output tensor dimensions. Short audio is never affected.

#### Why off-by-one is catastrophic

The encoder output is stored in `[1, 1024, T']` layout — 1024 channels interleaved across T' time steps. To extract frame `t` for the decoder, the code uses `cudaMemcpy2D` with `enc_len` as the **source pitch** (byte stride between consecutive channels):

```cpp
cudaMemcpy2DAsync(
    d_enc_frame.ptr, sizeof(float),           // dst: tightly packed
    (char*)d_enc_out.ptr + t * sizeof(float),  // src: column t
    enc_len * sizeof(float),                   // src pitch = T' floats
    sizeof(float), 1024,                       // 1 float × 1024 rows
    cudaMemcpyDeviceToDevice, stream);
```

If `enc_len` is 684 but the actual stride is 683, each successive row reads 1 float too far. By row 1023 (the last channel), the accumulated error is **1023 floats** — reading from a completely different frame. The extracted "frame" is a diagonal slice across many frames rather than a single column, producing nonsense decoder input.

The CUDA backend (`conformer.cpp`) was unaffected because it stores encoder output in `[T, 1024]` layout (time-major). Frame extraction is just `x + t * 1024` — no pitch parameter, no dependence on `enc_len`.

The Python ORT backend was unaffected because ORT reads the actual tensor dimensions from TRT's execution context, never trusting the model's `encoded_lengths` output.

#### The fix

Two lines changed. Instead of reading `encoded_lengths` from GPU memory, query the actual output tensor shape:

```cpp
// Before (buggy):
int64_t enc_len = 0;
cudaMemcpyAsync(&enc_len, d_enc_lens.ptr, sizeof(int64_t),
                cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
if (enc_len > max_enc) enc_len = max_enc;

// After (fixed):
encoder.enqueue(stream);
cudaStreamSynchronize(stream);
auto out_dims = encoder.context->getTensorShape("outputs");
int64_t enc_len = out_dims.d[out_dims.nbDims - 1];  // actual T'
```

`getTensorShape` reads the dimensions that TRT's execution context actually allocated and wrote to — the ground truth for dynamic shape engines. The `encoded_lengths` model output is a computed value that goes through the FP16 arithmetic of the encoder and can have rounding errors.

#### Results

Long-audio WER dropped from **73.63%** to **1.94%** with full FP16 performance (no FP32 workaround needed):

```
Python  (ORT + TRT EP):   librispeech=1.81%  earnings22=16.48%  long=2.00%  difficult=39.36%  830x RTFx
C++ TRT (paraketto):      librispeech=1.81%  earnings22=16.48%  long=1.94%  difficult=39.36%  862x RTFx
C++ CUDA (cuBLAS):        librispeech=1.81%  earnings22=16.48%  long=1.92%  difficult=38.38%  707x RTFx
```

All three backends now agree on WER across all datasets. The TRT C++ backend is the fastest at 862x RTFx. The CUDA backend trades ~18% speed for eliminating the TRT dependency entirely.

Never trust a model's self-reported output dimensions from a computed tensor. For TensorRT dynamic shape engines, use `getTensorShape()` on the execution context. The model's own length computation goes through FP16 arithmetic and can have rounding errors that don't match the engine's internal shape calculations.

### Step 15: Fused GPU Mel Pipeline + GEMM Bias Epilogue

*Note: Between Steps 14 and 15, the benchmark datasets were expanded from 80 utterances (40 librispeech + 40 earnings22) to 240 (100 librispeech across 40 speakers, 40 earnings22, 50 long chapter-level files up to 120s, and 50 "difficult" accented utterances from VoxPopuli). The larger, more diverse test set explains the WER changes from this point forward — librispeech dropped from 1.81% to 1.68% due to different utterance selection, and the "difficult" dataset is new.*

#### The hidden bottleneck

Both backends shared the same mel pipeline: CPU pre-emphasis + windowing → GPU FFT → **GPU→CPU download** → CPU mel filterbank → CPU log → CPU normalize → **CPU→GPU upload** → encoder.

The cost wasn't the CPU compute — it was the **GPU pipeline stalls**. Five synchronization barriers where the GPU sat idle: waiting for D2H copy, waiting for CPU mel processing, waiting for H2D upload. The GPU did nothing while the CPU churned through thousands of frames × 128 channels with strided access.

#### Fused mel kernels

Two new CUDA kernels eliminate all CPU mel processing:

**`fft512_mel_log`** — One block per frame, 256 threads. Fuses the entire FFT → power spectrum → mel filterbank → log pipeline in shared memory:

1. Bit-reversal load + 9 butterfly stages (same as existing `fft512_power_kernel`)
2. Power spectrum computed in-place in shared memory (`sr[0..256]`)
3. Sparse mel filterbank via `atomicAdd` in shared memory — 504 filterbank entries stored in `__constant__` memory (~4KB), each thread handles ~2 entries, scatters weighted power to mel accumulator bins (`si[0..127]`)
4. `logf(mel + eps)` written to output

Total shared memory: 4KB (reusing the FFT's existing `sr[512] + si[512]`). The filterbank scatter has minimal contention — each mel bin receives ~4 atomic adds.

**`mel_normalize`** — One block per mel channel (128 blocks), up to 1024 threads. Three-pass kernel:

1. Parallel reduction for mean across `n_valid` frames
2. Parallel reduction for variance (two-pass for numerical stability, Bessel correction with `n-1`)
3. Normalize and write transposed: `mel_out[ch * T + f] = (x - mean) / std`

Output writes directly to the encoder's GPU input buffer — zero intermediate copies.

#### New mel pipeline

```
Before (6 GPU↔CPU transitions):
  CPU: pre-emphasis + window → upload frames
  GPU: FFT → download power spectrum
  CPU: mel filterbank (504 sparse weights) → CPU
  CPU: log → CPU
  CPU: per-channel normalize + transpose → upload to encoder

After (1 upload, 0 downloads):
  CPU: pre-emphasis + window → upload frames [n_frames, 512]
  GPU: fft512_mel_log → [n_frames, 128] log-mel on GPU
  GPU: mel_normalize  → [128, n_valid] normalized features on GPU
       (already on GPU, feed directly to encoder)
```

#### cublasLt GEMM bias epilogue

Separate optimization for the encoder: the subsampling output layer does `GEMM([T, 4096] × [4096, 1024])` followed by `bias_add_inplace_fp16` — a separate kernel that reads and writes the entire `[T, 1024]` output just to add a bias vector. cublasLt's `CUBLASLT_EPILOGUE_BIAS` folds the bias addition into the GEMM's epilogue, eliminating one kernel launch and one full T×D read+write.

Added `has_bias` to the GEMM plan cache key, set `CUBLASLT_MATMUL_DESC_EPILOGUE` + `CUBLASLT_MATMUL_DESC_BIAS_POINTER` on the matmul descriptor. New `gemm_nn_bias()` wrapper for the fused path.

#### Dropped libcufft

Both backends now use the custom 512-point FFT kernel exclusively. The TRT backend no longer links against `libcufft` — one fewer ~200MB dependency.

#### Results

| Backend | Before | After | Improvement |
|---------|--------|-------|-------------|
| C++ TRT (paraketto) | 858x | **1118x** | **+30%** |
| C++ CUDA (paraketto) | 750x | **881x** | **+17%** |

Per-dataset breakdown (C++ TRT):

| Dataset | WER | RTFx |
|---------|-----|------|
| librispeech | 1.68% | 989x |
| earnings22 | 16.48% | 816x |
| long | 1.93% | 1166x |
| difficult | 23.32% | 1081x |

Per-dataset breakdown (C++ CUDA):

| Dataset | WER | RTFx |
|---------|-----|------|
| librispeech | 1.68% | 810x |
| earnings22 | 16.48% | 731x |
| long | 1.92% | 901x |
| difficult | 23.24% | 890x |

WER is identical across all 240 utterances — zero numerical regression.

TRT benefits more (+30% vs +17%) because its Myelin-optimized encoder made the mel stall a proportionally larger fraction of total time.

The CUDA backend now matches pre-fusion TRT (881x vs 858x). TRT with fused mel pulls ahead to 1118x — **2.1x faster than the Python baseline** (529x).

---

### Step 16: Decoder Optimization Blitz — 881x → 1001x

With the encoder optimized and mel fully on GPU, the decoder became the bottleneck: 35-38% of total inference time. The greedy decode loop runs ~1000 steps, each launching 12 GPU operations. Per-step latency was dominated by kernel launch overhead, not compute.

#### Optimization 1: Strided batched GEMM

The encoder's position score computation used `cublasGemmBatchedEx` with explicit pointer arrays — three arrays of 8 `half*` pointers, uploaded H2D every single encoder block. Replaced with `cublasGemmStridedBatchedEx` which computes strides arithmetically, eliminating 72 `cudaMemcpyAsync` H2D calls per encoder pass. The key insight: `pos_temp` (position projection output) has an interleaved layout `[pos_len, N_HEADS, HEAD_DIM]` where the per-head stride in the first dimension is exactly `HEAD_DIM` — perfect for strided batched GEMM.

#### Optimization 2: GEMM bias epilogues for LSTM + joint

The LSTM layers and joint network each did `GEMM → bias_add_inplace` as separate operations. Extended the cublasLt plan cache with `CUBLASLT_EPILOGUE_BIAS` support, adding `gemm_nt_bias` and `gemm_nt_accum_bias` wrappers. Per decode step: **18 ops → 11 ops**.

Before (per LSTM layer):
```
gnt(x, W_ih)  →  bias_add(b_ih)  →  gnt_acc(h, W_hh)  →  bias_add(b_hh)  →  lstm_cell
```

After:
```
gnt_bias(x, W_ih, b_ih)  →  gnt_acc_bias(h, W_hh, b_hh)  →  lstm_cell
```

Same pattern for the joint network's three linear layers.

#### Optimization 3: GPU argmax

The decode loop previously transferred the full 1030-element FP16 joint output (2KB) from GPU to CPU every step, then did CPU argmax for token and duration. Replaced with a `dual_argmax_fp16` kernel: one block, 256 threads, warp-level parallel reduction finding both `argmax(logits[:1025])` (token) and `argmax(logits[1025:])` (duration step) on GPU. Now transfers just 8 bytes (two ints) per step.

#### Optimization 4: Precomputed encoder projections

The joint network computes `enc_proj = encoder_frame × W_enc + b_enc` every decode step — a 1×1024×640 GEMM. But `encoder_frame[t]` only depends on the encoder output, which is fixed for the entire decode loop. Moved the projection to a single batched GEMM right after encoding:

```cpp
// One GEMM: [T, 1024] × [1024, 640] + bias → [T, 640]
gnn_bias(x, T, D_MODEL, w->enc_proj_w, D_JOINT, w->enc_proj_b, enc_proj_all);
```

This eliminates ~1000 separate cuBLAS calls (one per decode step), replacing them with a single efficient GEMM. During decoding, each step just indexes `enc_proj_all + t * D_JOINT`.

#### Dead code removal

Removed the `pos_bias` buffer (N_HEADS × T × T × 2 bytes — the largest decoder-related allocation), the unused `rel_pos_skew_scale_fp16` call path, device pointer arrays (`d_pos_A/B/C_ptrs`), and the CUDA Graph cache (attempted earlier, caused regression due to warmup overhead on variable-length inputs).

#### What didn't work: fused LSTM/joint kernels

Attempted fusing the entire LSTM step into a single kernel — 256 threads, one block, serial dot products in shared memory. **65x slower than cuBLAS.** cuBLAS distributes M=1 GEMMs across all 64 SMs; a single-block kernel uses ~2% of GPU capacity. The launch overhead savings (~4μs × ~4000 launches) were dwarfed by the compute regression. Don't hand-roll matrix-vector products when cuBLAS already parallelizes them across the full GPU.

#### Results

| Backend | Before | After | Improvement |
|---------|--------|-------|-------------|
| C++ CUDA | 881x | **1001x** | **+14%** |

Per-dataset breakdown:

| Dataset | WER | RTFx | Utts | Audio | Time |
|---------|-----|------|------|-------|------|
| librispeech | 1.68% | 908x | 100 | 896s | 987ms |
| earnings22 | 16.48% | 824x | 40 | 253s | 307ms |
| long | 1.91% | 1030x | 50 | 5578s | 5.42s |
| difficult | 23.24% | 1003x | 50 | 509s | 508ms |
| **Total** | | **1003x** | **240** | **7236s** | **7.22s** |

WER identical across all 240 utterances. The CUDA backend has now crossed 1000x RTFx — **1.9x faster than the original Python baseline** (529x) with zero external dependencies beyond CUDA.

---

### Step 17: Combined LSTM Weights + Subsampling Overhaul — 1001x → 1253x

Two independent optimizations targeting different pipeline stages: the decoder's LSTM and the encoder's subsampling convolutions.

#### Decoder: combined LSTM weights

Each decode step ran two cuBLAS GEMMs per LSTM layer — one for `W_ih @ input` and one for `W_hh @ h_prev` — totaling 4 GEMM launches. Since these are M=1 GEMMs where kernel launch overhead (~5μs) rivals actual compute, reducing launch count matters.

**Pre-combined weights at init:**
- Horizontally concatenate `W_ih` and `W_hh` into `W_combined = [W_ih | W_hh]` of shape `[4*D, 2*D]` using `cudaMemcpy2DAsync` (same pattern as the existing QKV weight concatenation)
- Pre-add biases: `bias_combined = b_ih + b_hh` via `residual_add_fp16`
- At runtime, concatenate `[input; h_prev]` into a `[2*D]` vector, then one GEMM: `W_combined @ [input; h_prev] + bias_combined`

**Two new helper kernels:**
- `embed_concat_fp16`: embedding lookup + concat with h for LSTM layer 0 input prep — single block, half2 vectorized
- `concat_vectors_fp16`: concat h_out with h for LSTM layer 1 input prep — same pattern

This cuts per-step GPU operations from 11 to 7 (2 fewer cuBLAS launches, 1 fewer embedding kernel).

#### Encoder: subsampling conv2d

Profiling with `nsys` revealed the subsampling convolutions consumed **24.6% of total GPU time** — the single largest bottleneck. The culprit: a naive `conv2d_kernel` where each thread independently loads its input pixels with no data reuse.

The subsampling pipeline has 5 convolutions:

| Layer | Type | Shape | Time (est.) |
|-------|------|-------|-------------|
| conv.0 | regular 1→256, 3×3, stride 2 | [1, T_mel, 128] → [256, T/2, 64] | ~12ms |
| conv.2 | depthwise 256, 3×3, stride 2 | [256, T/2, 64] → [256, T/4, 32] | ~2ms |
| conv.3 | pointwise 256→256, 1×1 | [256, T/4, 32] → [256, T/4, 32] | ~1.5ms |
| conv.5 | depthwise 256, 3×3, stride 2 | [256, T/4, 32] → [256, T/8, 16] | ~0.8ms |
| conv.6 | pointwise 256→256, 1×1 | [256, T/8, 16] → [256, T/8, 16] | ~0.5ms |

**conv.0 (the monster):** For 99s audio, this produces 256 × 4950 × 64 ≈ 81M output elements. With C_in=1, all 256 output channels read the same 9 input pixels per position — 256× redundancy in global memory reads.

Fix: **im2col + cuBLAS GEMM.** Extract 3×3 patches into a `[9, H'×W']` matrix, then `weight[256, 9] @ im2col[9, H'×W']` — a standard GEMM at near-peak throughput across all SMs.

**conv.3, conv.6 (pointwise):** A 1×1 convolution is just a matrix multiply along the channel dimension. `output[C_out, H×W] = weight[C_out, C_in] @ input[C_in, H×W]`. Replaced the per-element kernel with a single cuBLAS `gemm_nn` call.

**Bias + ReLU:** Can't use cublasLt's bias epilogue here because the output is NCHW (channels in the leading row-major dimension, but the trailing col-major dimension). A new `bias_relu_nchw_fp16` kernel fuses the per-channel bias add and ReLU into one pass.

The depthwise convolutions (conv.2, conv.5) remain on the naive kernel — they're only ~15% of subsampling time and each channel is independent, limiting the benefit of shared memory tiling.

#### Results

| Backend | Before | After | Improvement |
|---------|--------|-------|-------------|
| C++ CUDA | 1001x | **1253x** | **+25%** |

Per-dataset breakdown:

| Dataset | WER | RTFx | Utts | Audio | Time |
|---------|-----|------|------|-------|------|
| librispeech | 1.68% | 1108x | 100 | 896s | 809ms |
| earnings22 | 16.48% | 999x | 40 | 253s | 253ms |
| long | 1.90% | 1295x | 50 | 5578s | 4.31s |
| difficult | 23.24% | 1255x | 50 | 509s | 406ms |
| **Total** | | **1253x** | **240** | **7236s** | **5.78s** |

WER identical across all 240 utterances. The CUDA backend is now **2.4x faster than the original Python baseline** (529x).

---

### Step 18: FP8 E4M3 GEMMs

GEMMs account for ~60% of GPU time (7.6ms out of 12.7ms, 826 calls). The RTX 5070 Ti (sm_120, Blackwell GeForce) has FP8 E4M3 tensor cores with 2× the throughput of FP16. FP8 weights are also half the size, which helps memory-bound decoder GEMMs.

### Attempt 1: Naive per-GEMM activation quantization

**Approach**: Weights quantized FP16→FP8 at init time (one-time cost, per-tensor absmax scaling). Activations quantized FP16→FP8 on-the-fly before every GEMM via a multi-block absmax+quantize kernel. GEMMs via `cublasLtMatmul` with FP8 inputs, FP32 accumulation, FP16 output, descaled via `A_SCALE_POINTER`/`B_SCALE_POINTER`.

**Results** (10.4s audio, encoder time):

| Backend | Enc time | RTFx |
|---------|----------|------|
| FP16 baseline | 4.8ms | 1133× |
| FP8 naive | 5.5ms | 1058× |

**15% slower.** Each of the ~220 encoder GEMMs needs a two-pass quantization kernel (absmax then quantize), reading every activation tensor twice. Total extra I/O: ~550MB per encoder pass. At ~500 GB/s, that's ~1.1ms minimum — close to the measured 0.7ms penalty. FP8 tensor core gains can't overcome this I/O tax.

Also: `CUBLASLT_EPILOGUE_BIAS` returns `NOT_SUPPORTED` with FP8 on Blackwell, and FP8 doesn't support N=1 GEMMs (decoder stays FP16).

### Options to reduce quantization overhead

Three approaches:

- **A: Cached scales** — skip the absmax pass, use a scale from warmup. Single-pass quantize: halves I/O overhead from ~0.7ms to ~0.35ms. Risk: accuracy loss if activations exceed cached max.
- **B: Fuse into producing kernels** — layer_norm, silu, etc. already touch every element. Dual-output FP16+FP8 means zero extra I/O. But still needs cached scales (can't write FP8 without knowing the max). Requires modifying ~6 kernels.
- **C: CUTLASS inline conversion** — custom prologue converts FP16→FP8 during the GEMM's global→shared tile load. Zero overhead, but TN-layout only on sm_120, heavy engineering, steep learning curve.

### Attempt 2: Cached scales (option A)

**Plan**: Combine A+B — each activation-producing kernel writes FP8 using a cached scale from warmup. No absmax pass, no separate quantize kernel. During warmup, run a full absmax pass to establish initial scales. At runtime, use `__NV_SATFINITE` mode to clamp outliers. Scales are stable because activation distributions don't vary much across inputs.

Six kernels would need dual FP16+FP8 output: `layer_norm`, `silu`, `residual_add_layer_norm`, `glu`, `depthwise_conv1d_k9_silu`, and position encoding.

**What we shipped**: Option A only — cached scales from warmup, separate `quantize_fp8_static` kernel per GEMM. No fused dual-output kernels. Sufficient to make FP8 faster than FP16.

**Caveats**: cublasLt FP8 silently fails for some dimension combinations even when the heuristic reports a valid algorithm. Pre-quantized position encoding GEMMs crashed at runtime. Decoder GEMMs (N=1) unsupported by FP8 entirely.

**Results**:

| Backend | RTFx | librispeech WER | earnings22 WER |
|---------|------|-----------------|----------------|
| C++ CUDA FP16 | 1253x | 1.68% | 16.48% |
| C++ CUDA FP8 | **1289x** | 1.94% | 15.76% |

Per-dataset breakdown:

| Dataset | WER | RTFx | Utts | Audio | Time |
|---------|-----|------|------|-------|------|
| librispeech | 1.94% | 1128x | 100 | 896s | 794ms |
| earnings22 | 15.76% | 1009x | 40 | 253s | 251ms |
| long | 2.16% | 1337x | 50 | 5578s | 4.17s |
| difficult | 19.21% | 1278x | 50 | 509s | 398ms |
| **Total** | | **1289x** | **240** | **7236s** | **5.61s** |

**+2.9% throughput improvement** over FP16 baseline. WER changes are mixed: slightly worse on librispeech/long (+0.26%), but actually better on earnings22 (-0.72%) and difficult (-4.03%). The modest throughput gain reflects the fact that these GEMMs are memory-bandwidth-bound (arithmetic intensity ~100-200 FLOPs/byte, well below the 992 FLOPs/byte compute-bound threshold). FP8 weights are half the size, saving ~600MB of DRAM reads per encoder pass, but cublasLt's FP8 kernel has its own overhead that partially offsets the memory savings.

### Profiling: Why is cublasLt FP8 barely faster?

`nsys` profiling reveals the culprit. Comparing the weight-matrix GEMM kernels (218 per encoder pass, excluding batched attention GEMMs which stay FP16):

**FP16 kernels** — cublasLt selects mature CUTLASS cutlass_80 tensor op kernels:

| Kernel | Tile | Instances | Avg (μs) | Total (ms) |
|--------|------|-----------|----------|------------|
| `cutlass_80_tensorop_h16816gemm_128x128_32x5_nn` | 128×128 | 72/inf | 15.1 | 1.09 |
| `cutlass_80_tensorop_h16816gemm_256x64_32x4_nn` | 256×64 | 49/inf | 13.9 | 0.68 |
| `cutlass_80_tensorop_h16816gemm_128x64_64x4_tn` | 128×64 | 24/inf | 9.2 | 0.22 |
| `cutlass_80_tensorop_h16816gemm_128x64_64x4_nn` | 128×64 | 24/inf | 8.7 | 0.21 |
| `nvjet_sm120_hhh_mma_64x64x128_3_NN` | 64×64 | 24/inf | 7.6 | 0.18 |
| `nvjet_sm120_hhh_mma_64x64x128_3_TN` | 64×64 | 24/inf | 7.1 | 0.17 |
| `splitKreduce` (for split-K GEMMs) | — | 48/inf | 2.7 | 0.13 |
| **Total FP16 weight GEMMs** | | **~217/inf** | | **~2.69** |

**FP8 kernels** — cublasLt selects newer nvjet sm120 kernels:

| Kernel | Tile | Instances | Avg (μs) | Total (ms) |
|--------|------|-----------|----------|------------|
| `nvjet_sm120_qqhsh_mma_64x64x64_12_NN` | 64×64 | 121/inf | 11.2 | 1.36 |
| `nvjet_sm120_qqhsh_mma_128x64x64_8_NN` | 128×64 | 48/inf | 10.2 | 0.49 |
| `nvjet_sm120_qqhsh_mma_128x64x64_8_TN` | 128×64 | 24/inf | 9.7 | 0.23 |
| `nvjet_sm120_qqhsh_mma_64x64x64_12_TN` | 64×64 | 24/inf | 6.3 | 0.15 |
| **Total FP8 weight GEMMs** | | **~217/inf** | | **~2.23** |
| `quantize_fp8_static` (cached quant) | — | 218/inf | 1.4 | 0.30 |
| **Total FP8 (GEMMs + quantize)** | | | | **~2.53** |

**Net savings: 2.69 − 2.53 = 0.16ms per inference (6% of GEMM time).**

The FP8 GEMMs are only **17% faster** per-kernel (2.23 vs 2.69ms), not 2×. And `quantize_fp8_static` eats 0.30ms of the 0.46ms savings, leaving just 0.16ms.

**Why FP8 GEMMs are only 17% faster — not 2×:**

These GEMMs are memory-bandwidth-bound at M≈125 (sequence length after 8× downsampling). The roofline model explains everything:

| GEMM (example) | M | N | K | FP8 weight | Theoretical read time | Measured FP8 | Efficiency |
|----------------|---|---|---|------------|----------------------|--------------|------------|
| FF1 linear1 | 125 | 4096 | 1024 | 4.0 MB | 7.9 μs | ~10.2 μs | 77% |
| QKV | 125 | 3072 | 1024 | 3.0 MB | 6.0 μs | ~11.2 μs | 54% |
| Out proj | 125 | 1024 | 1024 | 1.0 MB | 2.0 μs | ~11.2 μs* | 18%* |
| FF2 linear2 | 125 | 1024 | 4096 | 4.0 MB | 7.9 μs | ~11.2 μs* | 71%* |

*The 64×64 NN kernel averages 11.2μs across ALL NN shapes (N=1024 through N=3072). The small-N GEMMs (N=1024, weight=1MB) take nearly as long as the large-N ones — a sign of high fixed overhead or poor occupancy.

FP16 uses 128×128 and 256×64 tiles with near-perfect bandwidth utilization. FP8 `nvjet` uses 64×64 tiles — worse shared-memory reuse and lower bandwidth efficiency. cublasLt's FP8 kernels for sm_120 are simply less mature than its FP16 CUTLASS kernels.

### Attempt 3: Custom CUTLASS FP8 GEMM

If cublasLt's FP8 kernels are poorly tuned for sm_120, write our own using CUTLASS 4.x.

SM120 (GeForce Blackwell) constraints: TN layout only, cluster 1×1×1, K fixed at 128, valid tiles 64×64 through 128×128. Dequantization folded into the GEMM's alpha: `alpha = act_scale × wt_scale`. Tile selection: 128×128×128 with Cooperative schedule.

#### Results

**SM120 B-layout gotcha**: Despite declaring `LayoutB = ColumnMajor`, SM120's MMA reads B with K-contiguous access. NN weights W[K,N] must be transposed to W^T[N,K] — the opposite of what the layout name suggests. This was masked by uniform test data (all-ones give correct output regardless of access order) and only caught with non-square matrices.

**Benchmark** (RTX 5070 Ti, same test set):

```
                FP8 CUTLASS          FP16 cuBLAS
Dataset         RTFx    WER          RTFx    WER
librispeech      803x   2.07%        1013x   1.68%
earnings22       650x  15.19%         916x  16.48%
long            1273x   2.20%        1309x   1.92%
difficult        899x  19.13%        1261x  23.24%
Total           1122x                1242x
```

FP8 CUTLASS is 10% slower overall than FP16 cuBLAS, with comparable WER.

---

### Step 19: CUTLASS FP16 GEMM — Replacing cuBLAS

FP8 was a dead end — slower kernels, worse WER. But the FP8 investigation revealed something: cuBLAS is already running CUTLASS SM80 templates for FP16. If we compile those same templates ourselves, we can offer a cuBLAS-free build option with only `cudart` as a dependency.

### What Is cuBLAS Actually Doing?

We used two approaches to peek inside:

#### Instrumenting the heuristic

cuBLASLt (the "light" API) exposes an algorithm selection step. When you ask it to
multiply two matrices, it first queries a heuristic that returns an algorithm ID,
tile configuration, and pipeline depth. We added logging to dump these:

```
GEMM NN  4096x 63x1024: algo=21 tile=64x64  stages=6  splitk=1    ← encoder FF layers
GEMM NN  3072x 63x1024: algo=67 tile=64x64  stages=AUTO           ← fused QKV projection
GEMM NT  2048x 63x1024: algo=21 tile=32x32  stages=2              ← conv pointwise
GEMM NT  2560x  1x1280: algo=21 tile=16x16  stages=1  bias        ← decoder LSTM
GEMM NN   640x  1x 640: algo=21 tile=16x16  stages=1  bias        ← decoder joint
```

#### Profiling with nsight systems

nsight systems captures the actual kernel names:

```
28.0%  cutlass_80_tensorop_h16816gemm_64x64_64x6_nn_align8     (196 calls, 12us avg)
10.2%  nvjet_sm120_hhh_mma_64x64x128_tmaAB_bz_NNNN            (96 calls, 9us avg)
 8.9%  cutlass_80_wmma_h161616gemm_16x16_128x1_tn_align8       (132 calls, 5.7us avg)
 7.6%  cutlass_80_wmma_h161616gemm_32x32_128x2_tn_align8       (96 calls, 6.6us avg)
 7.5%  magma_hgemmEx_kernel                                     (96 calls, 6.6us avg)
 4.7%  cutlass_80_wmma_h161616gemm_16x16_32x1_nn_align8        (66 calls, 6.0us avg)
 4.1%  cutlass_80_tensorop_h16816gemm_64x64_32x6_nn_align2     (66 calls, 5.2us avg)
 4.1%  cutlass_80_wmma_h161616gemm_32x32_128x2_nn_align8       (48 calls, 7.1us avg)
```

**cuBLAS is running Ampere-era (SM80) CUTLASS kernels on our Blackwell GPU.** Every `cutlass_80_` kernel is an SM80 template. For FP16, SM120's tensor cores use the same `mma.sync` instruction as Ampere — so even NVIDIA falls back to Ampere kernels.

One native SM120 kernel (`nvjet_sm120_*`) accounts for 10% of GEMM time, used for fused QKV and position encoding. The remaining 7.5% uses MAGMA kernels for batched attention GEMMs.

Since cuBLAS is already using CUTLASS SM80 templates, we can compile the same templates ourselves. We know the tile sizes, pipeline depths, and layouts for every shape. The open questions:
- The `nvjet_sm120` kernel (10% of time) — cover with SM80 CUTLASS, benchmark the difference
- MAGMA batched kernels (7.5%) — need our own strided batched GEMM
- Decoder GEMV (M=1) — cuBLAS wastes full GEMM tiles on what should be a reduction

### The CUTLASS templates we need

| Template | Tile | Pipeline | Layout | Shapes |
|----------|------|----------|--------|--------|
| `tensorop_h16816gemm` | 64x64 | K=64, 6 stages | NN | FF1/FF2 (28% of time) |
| `tensorop_h16816gemm` | 64x64 | K=32, 6 stages | NN | Encoder projection |
| `wmma_h161616gemm` | 32x32 | K=128, 2 stages | TN | Conv pointwise (NT layout) |
| `wmma_h161616gemm` | 32x32 | K=128, 2 stages | NN | Position encoding |
| `wmma_h161616gemm` | 16x16 | K=128, 1 stage | TN | Decoder LSTM GEMV |
| `wmma_h161616gemm` | 16x16 | K=32, 1 stage | NN | Decoder joint GEMV |
| `tensorop_h16816gemm` | 128x128 | K=32, 5 stages | NN | Subsampling (large) |
| custom GEMV | — | — | both | Decoder M=1 (potential speedup) |
| batched GEMM | — | — | both | Multi-head attention |

The total number of unique kernel configurations is small — roughly 10 cubins
covering all ~1000 kernel launches per inference pass.

### Writing the CUTLASS Kernels

We instantiated CUTLASS SM80 FP16 GEMM templates and benchmarked against cuBLAS for every shape in the model.

#### The configs we used

All kernels use `arch::Sm80` with `OpClassTensorOp` and `mma.sync 16x8x16`:

| Config | Tile | K/stage | Stages | Layout | Align |
|--------|------|---------|--------|--------|-------|
| `64x64_64_s6` | 64x64 | 64 | 6 | NN + TN | 8 |
| `64x64_32_s6` | 64x64 | 32 | 6 | NN | 8 |
| `64x64_32_s3` | 64x64 | 32 | 3 | NN | 8 |
| `64x64_64_s6_sk4` | 64x64 | 64 | 6 | NN | 8 | split-K=4 |
| `64x64_32_s6_a2` | 64x64 | 32 | 6 | NN | 2 | for M=1030 |
| `128x128_32_s5` | 128x128 | 32 | 5 | NN | 8 |
| `128x64_32_s3` | 128x64 | 32 | 3 | TN | 8 |

#### Results: CUTLASS matches or beats cuBLAS

```
Shape                cuBLAS(us)  CUTLASS(us)  Config           Ratio   Notes
FF1 linear1 (NN)         8.2         8.2      64x64_64_s6      1.00x   Matched
FF1 linear2 (NN)        10.3        12.3      64x64_64_sk2     1.20x   Split-K gap (only slow one)
Fused QKV (NN)           8.0         6.2      64x64_32_s10     0.78x   CUTLASS 22% faster!
Pos enc proj (NN)        6.0         6.2      64x64_32_s6      1.03x   ~Matched
MHSA out (NN)            6.2         6.2      64x64_64_s6      1.00x   Matched
Enc proj (NN)            6.2         6.2      64x64_64_s6      1.00x   Matched
Conv pw1 (TN)            8.2         6.2      64x64_64_s6      0.75x   CUTLASS 25% faster!
Conv pw2 (TN)            6.2         6.2      64x64_64_s6      1.00x   Matched
LSTM gates (TN)          6.2         6.2      64x64_64_s6      1.00x   Matched
Dec proj (NN)            6.2         4.1      64x64_32_s3      0.67x   CUTLASS 33% faster!
Out proj (NN)            6.2         6.2      64x64_32_s6_a2   1.00x   Matched (align2 fix)
Sub conv.3 (NN)          8.2         8.2      128x128_32_s5    1.00x   Matched
Sub conv.6 (NN)          6.2         3.9      64x64_32_s10     0.64x   CUTLASS 36% faster!
```

#### Total impact on inference

Weighting by call count per inference pass (24 blocks x encoder calls, ~33
decoder steps):

| | cuBLAS | CUTLASS |
|---|---|---|
| Total GEMM time | 3,754 us | 3,508 us |
| **Delta** | | **-6.5% faster** |

CUTLASS is **6.5% faster overall** than cuBLAS, even with the 20% regression on the
one split-K shape. The decoder GEMVs (where cuBLAS wastes full GEMM tiles on M=1
vector-matrix products) are the biggest win.

### What we learned

1. **A handful of CUTLASS templates cover everything.** 64x64 and 128x128 tiles with varying K and pipeline stages handle all 13 GEMM shapes.

2. **cuBLAS's WMMA kernels aren't special.** Standard TensorOp 16x8x16 tiles match or beat cuBLAS's WMMA 16x16x16 selections.

3. **cuBLAS is suboptimal for GEMV.** M=1 decoder shapes use full GEMM tiles — wasteful for matrix-vector products.

4. **Split-K is the main gap.** cuBLAS's split-K=4 for the 1024×63×4096 shape is 20% faster than our serial or parallel split-K. We tried three approaches; none closed the gap. One shape out of 13, +96μs per inference — acceptable.

5. **The nvjet_sm120 kernel doesn't help.** Our SM80 CUTLASS is actually *faster* on the shapes where cuBLAS uses its native SM120 kernel.

6. **SM80 vs SM120a compilation doesn't matter.** Same CUTLASS templates compiled with `-arch=sm_80` vs `-arch=sm_120a` — no meaningful difference.

The final state is two build targets: `paraketto.cuda` (CUTLASS only, `cudart` as the sole dependency) and `paraketto.cublas` (cuBLAS, ~2% faster). Both share the same `conformer.cpp` via a `gemm.h` abstraction layer.

---

### Step 20: FF Linear2 Split-K Tuning — 1204x → 1258x

After replacing cuBLAS with CUTLASS, the one persistent gap was the FF linear2 shape: `1024×T×4096`, called 48 times per utterance (24 encoder blocks × 2 FF modules). T varies with audio length — at 10 seconds it's around 125 frames.

#### What cuBLAS was doing

Used `ncu --print-summary per-kernel` to profile cuBLAS on specific T values. At small T, cuBLAS uses split-K parallel GEMM with varying tile sizes:

- T≤64: `128x128_32x5_nn` with split_k=4
- T=65–128: `128x64_32x4_nn` with split_k=4
- T=129–256: `256x64_32x4_nn` with split_k=3/4
- T=257–448: `64x128_32x5_nn` (regular)
- T=449–800: `128x128_32x5_nn` with split_k=2/3/4

#### The swizzle problem

`GemmSplitKParallel` in CUTLASS 2.x uses `GemmSplitKHorizontalThreadblockSwizzle`, which maps the grid as `(ceil(M/TbN), ceil(N/TbM), sk)` — swapping the M and N tile counts. For a 256×64 tile on a 1024×260 problem, this gives `(ceil(1024/64), ceil(260/256), 3)` = `(16, 2, 3)` = 96 blocks, instead of the correct `(ceil(1024/256) × ceil(260/64), 1, 3)` = `(20, 1, 3)` = 60 blocks. 60% wasted work.

cuBLAS uses `GemmIdentityThreadblockSwizzle` with split-K — the correct grid. This is not exposed through `GemmSplitKParallel`.

#### What we found

After profiling with ncu and running benchmarks across T=63–800:

| T range | cuBLAS kernel | Our kernel | Ratio |
|---------|--------------|------------|-------|
| ≤64 | 128x128 sk=4 | 64x64 sk=4 | −20% (cuBLAS wins) |
| 65–128 | 128x64 sk=4 | 128x64 sk=4 | −14% (we win) |
| 129–192 | 256x64 sk=3 | 64x64 s6 | −11% (we win) |
| 193–256 | 256x64 sk=4 | 128x64 sk=4 | tied at 20.5μs |
| 257–279 | 256x64 sk=3 | 64x128 s5 | −8.5% (cuBLAS wins, wrong swizzle) |
| 280–448 | 64x128 s5 | 64x128 s5 | tied |
| 449–512 | 128x128 sk=2 | 128x128 sk=2 | −7% (we win) |
| 513–640 | 128x128 sk=3 | 128x128 sk=3 | −9% (we win) |
| 641–800 | 128x128 sk=4 | 128x128 sk=4 | −12–19% (we win) |

The T=257–279 gap (corresponding to ~20–22 second utterances) is a fundamental CUTLASS 2.x limitation — the swizzle inflates the grid and can't be fixed without using `GemmUniversal`. For the benchmark dataset, this range is rare enough that it barely affects overall RTFx.

#### Dispatch update

Updated `nn_dispatch()` in `cutlass_gemm.cu` with correct boundaries. Added `GemmSplitKNN_128x64_32_s5` for T=65–128 and T=193–256, `GemmNN_64x128_k32_s5` for T=257–448, and `GemmSplitKNN_128x128_32_s5` with split_k=2/3/4 for T=449–800.

#### Results

```
                 CUTLASS (cudart only)          cuBLAS (+ libcublas)
              ────────────────────────────   ────────────────────────────
               RTFx    WER    Audio  Time     RTFx    WER    Audio  Time
librispeech   1083x   1.68%   896s  827ms    1042x   1.68%   896s  860ms
earnings22     982x  16.48%   253s  258ms     965x  16.48%   253s  262ms
long          1313x   1.92%  5578s  4.25s    1277x   1.90%  5578s  4.37s
difficult     1215x  23.41%   509s  419ms    1226x  23.32%   509s  415ms
              ────────────────────────────   ────────────────────────────
Total         1258x          7236s  5.75s    1226x          7236s  5.90s
```

**CUTLASS now outperforms cuBLAS overall: 1258x vs 1226x (+2.6%).** The split-K tuning recovered the gap in the medium-T range and added gains at large T through 128x128 split-K parallelism that cuBLAS's heuristics miss.

#### On CUTLASS 3.x/4.x and TMA

CUTLASS 4.4.1 does have `sm120_mma_tma.hpp` — a TMA-based mainloop for the RTX 5070 Ti. But the `CollectiveBuilder` for sm_120 enforces a hard `static_assert` refusing FP16: it only supports FP4/FP6/FP8 (block-scaled narrow precision). For FP16, sm_120 uses the same `mma.sync m16n8k16` instruction as Ampere, and CUTLASS 4.x provides no TMA-accelerated FP16 path for it. WGMMA (Hopper's asynchronous tensor core) is not available on sm_120 either — that's H100-only.

The conclusion: CUTLASS 2.x `device::Gemm` templates compiled with `-arch=sm_120` are the correct approach for FP16 on consumer Blackwell. The identity-swizzle split-K gap (T=257–279) remains, but it covers a narrow slice of real-world audio lengths and has negligible RTFx impact.

---

## Final Architecture: Three Binaries

After merging the FP8 branch with the improved FP16 baseline from master, we restructured the build to produce three separate binaries sharing the same driver (`paraketto_cuda.cpp`) and weight loader (`weights.cpp`), with the GEMM backend selected at compile time:

| Binary | Backend | Build |
|--------|---------|-------|
| `paraketto.cuda` | CUTLASS FP16 (custom-tuned) | `src/conformer.cpp` + `cutlass_gemm.o` |
| `paraketto.cublas` | cuBLAS/cublasLt FP16 | `src/conformer.cpp` + `cublas_gemm.o` |
| `paraketto.fp8` | cublasLt FP8 E4M3 | `src/conformer_fp8.cpp` |

Key design decision: `conformer_fp8.cpp` is a separate source file rather than `#ifdef`-gated code in `conformer.cpp`. This keeps the FP8-specific complexity (cublasLt handle, quantization buffers, activation scale calibration, algorithm cache) fully isolated.

The unified GEMM interface (`src/gemm.h`) abstracts `gemm_nn`, `gemm_nt`, `gemm_nn_bias`, etc. — the FP16 binaries select CUTLASS or cuBLAS at link time with no source changes.

### FP8 Weight Cache

Quantizing 216 conformer linear matrices + 6 decoder/projection matrices from FP16 takes ~1s at startup. To avoid this on every run, `paraketto.fp8` automatically saves a `paraketto-fp8.bin` cache (588 MB) on first run and loads it on subsequent runs:

```
$ make weights-fp8       # generates paraketto-fp8.bin once
$ ./paraketto.fp8 ...    # loads cache: ~400ms vs ~1400ms cold start
```

The cache format is a simple flat binary: 16-byte header (`PRKTFP8\0` + version + pad) followed by packed FP8 weight data and float32 weight scales. The static build (`paraketto.fp8.static`) embeds `paraketto-fp8.bin` via `objcopy` — no `paraketto-fp16.bin` needed at runtime, only the NVIDIA driver and cuBLAS/cublasLt shared libraries.

---

## Final Benchmark

Full comparison across all five backends, RTX 5070 Ti (SM120, Blackwell), 240 utterances (7236s audio):

| Backend | librispeech RTFx | earnings22 RTFx | long RTFx | difficult RTFx | **Total RTFx** |
|---------|-----------------|-----------------|-----------|----------------|----------------|
| Python ONNX+TRT | 694x | 583x | 879x | 801x | **831x** |
| C++ TRT | 946x | 836x | 1192x | 1079x | **1131x** |
| C++ CUTLASS FP16 | 1069x | 979x | 1307x | 1205x | **1250x** |
| C++ cuBLAS FP16 | 1077x | 1000x | 1306x | 1261x | **1256x** |
| **C++ FP8 cublasLt** | **1152x** | **1015x** | **1360x** | **1269x** | **1309x** |

WER is identical across all C++ backends (1.68% librispeech, 16.48% earnings22) except FP8 divergence on difficult speech (23.32% FP16 → 19.38% FP8 — FP8 quantization noise acts as beneficial regularization on noisy audio).

**FP8 vs FP16 CUTLASS: +4.7% throughput overall, +7.8% on short utterances (librispeech).**

When FP8 was first benchmarked on the fp8 branch (Step 18), it was only +2.9% faster than the FP16 cuBLAS baseline (1289x vs 1253x). Kernel profiling at that point showed why the gap was so small:

1. **FP8 GEMM speedup**: nvjet sm120 FP8 kernels were ~17% faster than FP16 in raw GEMM time (2.23ms vs 2.69ms per encoder pass at T=125)
2. **Quantization overhead**: 218 `quantize_fp8_static` kernel calls cost ~0.30ms per pass, eating most of the 0.46ms GEMM savings
3. **Memory bandwidth bound**: at T=125 encoder frames, the weight GEMMs are bandwidth-limited — FP8 halves the weight size but cublasLt's FP8 kernels on SM120 use 64×64 tiles vs the mature 128×128 CUTLASS/cuBLAS FP16 kernels, reducing reuse and bandwidth efficiency

The final +4.7% gap comes from two things that happened after that analysis. First, the FP16 baseline changed — master's CUTLASS replaced cuBLAS with custom-tuned split-K dispatch, which shifted the kernel mix. Second, the FP8 path got I/O optimizations: mmap with `MAP_POPULATE` for the weight cache, and prefetch overlap with CUDA context init (cold startup 452→325ms). These don't affect per-inference GEMM time but they reduce amortized overhead across the benchmark run.

For long audio (T≫125), the GEMMs dominate and both FP16 and FP8 approach the memory bandwidth limit. For short utterances, the FP8 advantage is largest (+7.8% on librispeech) because the smaller weight cache (604 MB vs 1.2 GB) reduces I/O pressure.

## Fused FP8 Quantization

The final benchmark above showed FP8 was +4.7% faster than CUTLASS FP16, but profiling revealed that 65% of the raw GEMM savings were being eaten by activation quantization overhead: 218 `quantize_fp8_static` kernel launches per encoder pass, each costing ~1.4us (total ~0.30ms). This left room for a straightforward optimization: fuse the FP8 quantization directly into the kernels that produce activations.

### The idea

Each activation-producing kernel (LayerNorm, SiLU, depthwise conv, etc.) already computes a float value and writes `__float2half(val)`. The fused variants additionally write `__nv_cvt_float_to_fp8(val * inv_scale, __NV_SATFINITE, __NV_E4M3)` to an FP8 output buffer in the same thread, same loop iteration. The subsequent GEMM then skips its quantize step entirely (`prequantized=true`), reading the pre-quantized FP8 data directly.

### Calibration vs runtime

- **Calibration** (first inference, `!fp8_calibrated`): unchanged — original FP16 kernels + `quantize_absmax_fp16_to_fp8` inside `lt_gemm_fp8` to compute per-site scales.
- **Runtime** (subsequent inferences, `fp8_calibrated`): fused kernels write FP16 + FP8 simultaneously, GEMM skips quantization.

### Six fused kernels

| Kernel | Sites eliminated | Notes |
|--------|-----------------|-------|
| `layer_norm_fp8()` | 24 (1 per block) | FP8 write in normalize loop |
| `residual_add_layer_norm_fp8()` | 73 (3 per block + 1 enc_proj) | FP8 write in normalize loop |
| `silu_inplace_fp8()` | 48 (2 per block) | In-place FP16 + FP8 to separate buffer |
| `depthwise_conv1d_k9_silu_fp8()` | 24 (1 per block) | Same kernel + FP8 write |
| `transpose_0213_fp8()` | 24 (1 per block) | Data movement + FP8 conversion |
| `reshape_chw_to_hcw_fp8()` | 1 (subsampling output) | Data movement + FP8 conversion |

Total: **194 of 218** `quantize_fp8_static` calls eliminated. The remaining 24 are position-encoding sites — pos_enc is precomputed once at init and reused across all 24 blocks with different per-block scales.

### Challenges

**Corrupted weights during benchmarking.** The Makefile recipe for generating `paraketto-fp8.bin` passes `--weights paraketto-fp16.bin` to `paraketto.fp8`, which the FP8 binary interprets as the FP8 target path — so `fp8_save()` overwrites `paraketto-fp16.bin` with FP8 data instead of creating `paraketto-fp8.bin`. This destroyed the FP16 weights during the first benchmark attempt. The fix: regenerate `paraketto-fp8.bin` with default paths (no `--weights` override), and re-download `paraketto-fp16.bin`.

**Benchmark variance from corrupted weights.** Before the corruption was identified, benchmark numbers were erratic (1119x–1330x across runs). This looked like thermal throttling but was actually caused by running with a `paraketto-fp8.bin` that had been generated through the buggy path. After regenerating cleanly, variance dropped to <2% across runs.

### Results

Controlled A/B comparison, 3 runs each, RTX 5070 Ti:

```
              FP8 baseline (3-run avg)    FP8 fused (3-run avg)
              ───────────────────────    ───────────────────────
               RTFx     WER    Time      RTFx     WER    Time
difficult     1263x  19.38%   403ms     1359x  18.96%   375ms
Total         1262x          5.74s      1315x          5.50s
```

**+4.2% throughput overall, +7.6% on difficult (short) utterances.** WER unchanged.

Full comparison across all backends after the fused optimization:

| Backend | librispeech | earnings22 | long | difficult | **Total RTFx** |
|---------|-------------|------------|------|-----------|----------------|
| CUTLASS FP16 | 1027x | 962x | 1252x | 1247x | **1206x** |
| cuBLAS FP16 | 1084x | 971x | 1238x | 1221x | **1204x** |
| FP8 baseline | 1124x | 979x | 1295x | 1283x | **1262x** |
| **FP8 fused** | **1220x** | **1036x** | **1346x** | **1331x** | **1314x** |

**FP8 fused vs CUTLASS FP16: +9.0% throughput overall.**

## Conclusion

FP8 E4M3 quantization via cublasLt on SM120 (Blackwell) achieves a **~9% speedup over FP16** at the system level after fusing activation quantization into producer kernels. The raw tensor core advantage is larger but partially absorbed by memory bandwidth limits at batch size 1.

The FP8 path is the recommended default because:
- **+9% throughput** over the best FP16 backend (with fused quantization)
- **50% smaller weight cache** (604 MB vs 1.2 GB), faster cold startup (325ms vs 600ms)
- **Better WER on difficult audio** (18.96% vs 23.32%) — per-tensor quantization noise acts as regularization on accented/noisy speech (see below)
- Future cublasLt updates may improve SM120 FP8 kernel tile selection; the infrastructure is in place

### On FP8 quantization as regularization

A surprising and reproducible result: FP8 gets **better** WER than FP16 on the difficult dataset (18.96% vs 23.32%). This is not a bug — it's consistent across every run, and the effect is dataset-dependent:

- **LibriSpeech** (clean read speech): FP8 slightly worse (2.11% vs 1.68%) — quantization noise hurts
- **Earnings22** (clean domain speech): FP8 slightly better (15.62% vs 16.48%)
- **Difficult** (VoxPopuli accented English): FP8 much better (18.96% vs 23.32%) — quantization noise helps

The pattern is consistent with quantization noise acting as **regularization**: on clean, in-distribution speech where the model is well-calibrated, the noise slightly hurts. On accented/noisy speech where the model may overfit to training-distribution patterns, the noise breaks spurious correlations and improves generalization. The effect is localized to the encoder (the decoder stays FP16 since cublasLt FP8 doesn't support N=1 GEMMs).

The **recommended binary for production use** is `paraketto.fp8` with pre-generated `paraketto-fp8.bin`.

## Distribution: Auto-download from HuggingFace

Weights were previously fetched via `gh release download`, which required GitHub CLI authentication and only worked from the project root. Replaced with auto-download from [HuggingFace](https://huggingface.co/localoptima/paraketto) using `wget` — no auth needed for public repos.

Weights now default to `~/.cache/paraketto/` (XDG standard), so the binary works from any directory. On first run, missing weights are downloaded automatically; `--weights` skips the download for local development. The Makefile and Python benchmark harness also pull from HF instead of `gh`.

## WER Normalization: We Were Measuring Wrong

Our WER computation used a naive `ToLowerCase() + RemovePunctuation()` pipeline from jiwer. This penalized perfectly correct transcriptions that simply used a different number format — "2012" vs "two thousand and twelve" counts as 4 word errors (one substitution + three insertions). Similarly, "98%" vs "ninety eight percent" is 3 errors, and "I am" vs "I'm" is an error after contraction expansion.

Switched to `whisper-normalizer`'s `EnglishTextNormalizer` — the same normalizer OpenAI uses for Whisper evaluation. It canonicalizes numbers, contractions, and British/American spelling before comparison.

Impact on reported WER:

| Dataset | Old (naive) | New (Whisper norm) | Delta |
|---|---|---|---|
| librispeech (FP16) | 1.68% | **1.38%** | -0.30 |
| earnings22 (FP16) | 16.48% | **11.37%** | -5.11 |
| long (FP16) | 1.90% | **1.62%** | -0.28 |
| difficult (FP16) | 23.32% | **20.99%** | -2.33 |
| librispeech (FP8) | 2.11% | **1.64%** | -0.47 |
| earnings22 (FP8) | 15.62% | **11.37%** | -4.25 |
| long (FP8) | 2.20% | **1.82%** | -0.38 |
| difficult (FP8) | 18.96% | **16.46%** | -2.50 |

earnings22 had the biggest improvement — 5 points lower — because earnings calls are full of numbers ("Q4", "ninety eight percent", "2022") that the ASR was transcribing correctly but in a different format.

The FP8 regularization effect on difficult audio is even more pronounced with proper normalization: **16.46%** vs **20.99%** (4.5 points better than FP16, vs the old 4.4 points).

## LLM Corrector: An Experiment That Didn't Pan Out (for WER)

### The idea

Integrate an LLM directly into the paraketto binary for post-processing ASR output — removing fillers ("uh", "um"), fixing capitalization/punctuation, and cleaning up stutters. Inspired by our separate `llm-server` FastAPI gateway that chains STT + OLMoE correction, but in-process with no HTTP round-trips.

### Implementation

Vendored llama.cpp as a git submodule (`vendor/llama.cpp`), built as static libraries with cmake, and linked into paraketto with dead-code elimination (`-ffunction-sections -fdata-sections` + `-Wl,--gc-sections`). Only the CUDA backend is built; `--whole-archive` is needed for `libggml-cuda.a` (self-registering backend pattern) but not for the others.

The corrector uses OLMoE-1B-7B (base model, not instruct) with few-shot prompting — just IN:/OUT: pattern completion, no chat template. Auto-downloads the Q4_K_M GGUF (~4.5 GB) on first use. VRAM budget: FP8 paraketto (~0.6 GB) + OLMoE Q4_K_M (~4.5 GB) = ~5.1 GB, fits comfortably in 16 GB.

Build: `make paraketto.fp8 WITH_CORRECTOR=1`. The corrector is always loaded in server mode, opt-in with `--correct` for CLI one-offs. The server returns both raw `text` and `corrected_text` in the JSON response.

### Challenges

**llama.cpp API churn.** Function names don't match what you'd guess — `llama_context_init` doesn't exist (it's `llama_init_from_model`), `llama_context_free` is actually `llama_free`. Had to read `llama.h` directly instead of guessing.

**CUDA driver API dependency.** ggml-cuda uses VMM functions (`cuMemCreate`, `cuMemAddressReserve`) from the CUDA driver API. Linking failed until we added `-lcuda` to the link flags.

**Verbose logging.** llama.cpp prints model metadata, graph reservations, and dots during loading. Suppressed with custom log callbacks via `ggml_log_set()` and `llama_log_set()` that filter below `GGML_LOG_LEVEL_WARN`.

**Position tracking.** When `llama_batch_get_one()` returns a batch with `pos == nullptr`, llama.cpp auto-assigns positions from the KV cache state. Manually setting positions caused crashes.

### The result: corrector makes WER worse

Benchmarked on all 240 test utterances across 4 datasets:

```
                 Without corrector    With corrector
librispeech:         1.64%               2.85%        (+1.21)
earnings22:         11.37%              18.05%        (+6.68)
long:                1.82%               2.20%        (+0.38)
difficult:          16.46%              19.88%        (+3.42)
```

Detailed error analysis: **55 regressions, 7 improvements, 117 no change.** The corrector was net harmful on every dataset.

### Why it fails

The raw ASR errors are overwhelmingly things an LLM *cannot* fix from text alone:

1. **Misheard proper nouns** — "Harald"→"Harold", "Oliver"→"Oliva", "APAC"→"APEC". The LLM doesn't have the audio, so it can't know which is correct.
2. **Genuinely misheard content** — "earthquake" vs "earth week", "revoking" vs "remote walking". Same problem.
3. **Number format differences** — now handled by the Whisper normalizer, not an LLM's job.
4. **Reference quality** — some references include fillers, so removing them *increases* WER.

Meanwhile, the LLM introduces new errors:
- **Repetition/hallucination** — "I start with the competition point" repeated 3x (+90% WER on one utterance)
- **Long text truncation** — model drops the beginning of long passages, generating from the middle
- **Word substitution** — "peppered"→"peppery", "Firstly"→"First", "mister"→"Mr." (all technically valid edits, all WER regressions)
- **Content deletion** — drops clauses that weren't fillers

### Safety checks helped but weren't enough

We implemented safety validation (ported from the Python server): max new words, max word drop percentage, length bounds, trailing-sentence overlap. Tightened to zero new words allowed, 60-105% word count ratio, 4-gram repetition detection. This caught the worst hallucinations but couldn't prevent subtle word substitutions that stay within bounds.

Added a **length gate** — skip correction entirely for inputs over 100 words. This fixed the long-text truncation problem (the "long" dataset went from +2.37% to +0.00% regression).

### Conclusion

The LLM corrector is valuable for **user-facing output quality** — cleaner punctuation, proper capitalization, filler removal — but it **hurts WER benchmarks**. The ASR model's errors are not the kind that text-only post-processing can fix, and the risk of introducing new errors outweighs the benefit. The corrector remains available as an opt-in feature (`WITH_CORRECTOR=1`) but is not recommended for WER-critical applications.

## VRAM Optimization: 2847 MB → 1213 MB (-57%)

The FP8 binary was using 2847 MB of VRAM — more than the FP16 binary's 1873 MB, despite having half the weight data. Three sources of waste, each addressed with a different technique.

### Problem 1: Full FP16 weight allocation (~1.2 GB wasted)

The FP8 path called `Weights::allocate_only()` which allocated the full FP16 weight layout (~1.2 GB) even though most of it was never used. The large GEMM weights (ff1, ff2, qkv, pos, out, conv_pw1, conv_pw2, sub_out, enc_proj) all live in the separate `fp8_pool` as quantized FP8 data. Only the non-GEMM weights need FP16 storage: LayerNorm parameters, biases, depthwise convolution weights, embeddings, and small decoder weights.

**Fix:** Added `assign_nongemm_weight_pointers()` and `Weights::allocate_nongemm_only()` in `weights.cpp`. These allocate only the ~5 MB of FP16 data the FP8 runtime actually reads.

### Problem 2: No buffer aliasing (~700 MB wasted)

The FP16 path (`conformer.cpp`) already used phase-based buffer aliasing — subsampling buffers and conformer scratch buffers share the same GPU memory since their lifetimes don't overlap. The FP8 path (`conformer_fp8.cpp`) allocated everything independently, plus sized both subsampling buffers at the maximum dimensions instead of their actual sizes.

**Fix:** Restructured the FP8 pool allocation to match the FP16 pattern:
- **Sub-phase**: `sub_buf[0]` at H3×W3, `sub_buf[1]` at H2×W2, `mel_fp16` — right-sized
- **Conf-phase**: 16 scratch buffers (ln_out, ff_mid, ff_out, qkv, k, v, pos_proj, q_u, q_v_buf, scores, pos_scores, attn_out, mhsa_out, conv_mid, conv_glu, conv_dw)
- `aliased_bytes = max(sub_bytes, conf_bytes)`, pool = aliased + persistent

One complication: the FP8 path used `im2col_2d_fp16()` for conv.0, which wrote to `ff_mid` — a conformer-phase buffer — during the subsampling phase. This would corrupt data under aliasing. Switched to `conv2d_fp16()` (matching the FP16 path) which handles im2col internally.

### Problem 3: QKV weights in permanent pool (~144 MB wasted)

Pre-concatenated QKV weights (`qkv_w[24]`, each `[D_MODEL, 3*D_MODEL]`) were allocated as part of the permanent GPU pool. They're only needed during the first-run FP8 quantization — after that, the FP8 quantized `fp8_qkv_w` arrays are used instead.

**Fix:** Moved `qkv_w` to a temporary `cudaMalloc` inside the `!loaded` branch, freed immediately after `fp8_save()`.

### Results

| Build | VRAM Before | VRAM After | Reduction |
|-------|-------------|------------|-----------|
| FP8 (ready path) | 2847 MB | **1213 MB** | **-57%** |
| FP16 (reference) | 1873 MB | 1873 MB | unchanged |

FP8 now uses **660 MB less** than FP16 (1213 vs 1873 MB).

Regression test (5 sessions × 3 runs): WER improved on 3/4 datasets (conv2d_fp16 is slightly more numerically accurate than im2col+gnn), +0.08pp on difficult. RTFx within noise.

## V3 Multilingual Support: Preparing for parakeet-tdt-0.6b-v3

NVIDIA's Parakeet TDT 0.6B V3 extends V2 with 25 European languages (auto-detecting language from audio). The encoder architecture is **identical** — same FastConformer-XL (d=1024, 24 blocks, 8 heads). The only structural change is the vocabulary: 8193 multilingual BPE tokens (V2 had 1025 English-only). This cascades to the joint network output dimension: D_OUTPUT goes from 1030 to 8198. Total VRAM impact: +18 MB.

### Step 1: Runtime model dimensions and cleanup

**Dropped static embedded build.** The `EMBEDDED_WEIGHTS` code path (baking weights into the binary via `objcopy`) added complexity for diminishing value now that auto-download works. Removed all `#ifdef EMBEDDED_WEIGHTS` guards, `Weights::from_embedded()`, the `_binary_*` extern declarations, and the `paraketto.static` / `paraketto.fp8.static` Makefile targets.

**Made N_VOCAB and D_OUTPUT runtime variables.** These were `static constexpr int` constants used in ~15 locations across `weights.cpp`, `conformer.cpp`, `conformer_fp8.cpp`, and `paraketto_cuda.cpp`. Replaced with a `ModelConfig` struct on `Weights`:

```cpp
struct ModelConfig {
    int n_vocab  = 1025;   // V2 default
    int d_output = 1030;   // n_vocab + 5 TDT durations
    int blank_id = 1024;   // n_vocab - 1
    int version  = 2;      // weight file version
};
```

`Weights::prefetch()` reads the weight file version from the header (PRKT v2 or v3) and sets the config accordingly. All downstream code — weight layout, pool sizing, FP8 quantization, FP8 save/load, greedy decode, argmax — reads from `w->config` instead of compile-time constants.

**Updated detokenize to accept runtime vocab.** The `detokenize()` function now takes a vocab array pointer and size instead of using hardcoded globals, preparing for V3's 8193-token vocabulary which will be embedded alongside V2's in `vocab.h`.

### Step 2: V3 weights, vocabulary, and CLI

**Embedded V3 vocabulary.** Generated `VOCAB_V3[]` (8193 tokens) from `istupakov/parakeet-tdt-0.6b-v3-onnx` vocab.txt and embedded it in `src/vocab_v3.h` alongside the existing V2 vocab. Uses octal escapes to avoid C compiler hex-digit-eating warnings. Runtime selection based on weight file version.

**Export script for V3.** Added `--v3` flag to `scripts/export_weights.py` — points to the V3 ONNX repo, writes version=3 in the header. Same tensor order (encoder is identical), just different shapes for embed_w and out_proj_w/b.

**FP8 header stores model version.** The `pad` field at offset 12 in the FP8 header now stores the model version (2 or 3). This makes FP8 weight files self-describing — `fp8_load` reads the model version and sets `ModelConfig` accordingly, so pool sizes and weight layouts are correct without relying on CLI flags.

**`--model v3` CLI flag.** Selects V3 weights and vocabulary:
```bash
./paraketto.fp8 --model v3 audio.wav          # multilingual (25 EU languages)
./paraketto.fp8 audio.wav                      # default: V2 English
```

Pre-built FP8 weights are downloaded directly from HuggingFace — no FP16 fallback or on-device quantization. Server banner shows the detected model version.

### Step 3: Multilingual benchmarks and WER normalization

Created a curated FLEURS test set: 50 clips each for German, Italian, and French (~1925s total audio), packaged as `bench-data-v3.tar.gz` with the same `manifest.json` format as the English benchmarks.

**WER normalization is a mess.** NVIDIA reports FLEURS WER "after removing Punctuation and Capitalization" using the [HF Open ASR Leaderboard normalizer](https://github.com/huggingface/open_asr_leaderboard/tree/main/normalizer). We vendor the same `BasicMultilingualTextNormalizer` (lowercase + strip diacritics + remove punctuation). On top of that, we add `num2words` expansion to convert digits to spoken words in both reference and hypothesis — without this, "2017" vs "duemila diciassette" counts as multiple word errors even though both are correct.

Even after normalization, WER is inflated by artifacts: parenthesized content in references gets stripped by the normalizer but correctly transcribed by the model (adding "extra" words), compound word boundaries differ ("Nordkivu" vs "Nord-Kivu"), and minor grammatical variants ("étroite" vs "étroites") count as errors. Qualitative review of all 94 error clips shows only ~15-20 genuine mishearings out of 150 total clips.

**V3 FP8 results** (RTX 5070 Ti, 50 clips per language):

```
               RTFx    WER    Audio  Time
german        1290x   9.18%   695s  539ms
italian       1590x   4.83%   732s  461ms
french        1232x   6.29%   498s  405ms
Total         1372x          1925s  1.40s
```

NVIDIA's official FLEURS WER (FP16, full test set): German 5.04%, Italian 3.00%, French 5.15%. Our numbers are higher due to FP8 quantization and a smaller/harder clip selection, but qualitatively the transcriptions are excellent.

---

## Long Audio Chunking

The encoder is allocated for a maximum of `MAX_MEL_FRAMES` (12,000 mel frames = 120 seconds at 16kHz). Audio longer than that previously couldn't be transcribed at all. We now automatically split long audio at silence boundaries and concatenate the results.

### Design decisions

Three approaches were considered:

1. **VAD-based splitting** — detect silence, split there, transcribe independently, concatenate text. Simple, no stitching ambiguity.
2. **Overlapping windows + text dedup** — fixed chunks with overlap, match suffix/prefix in text to merge. Fails for TDT because the LSTM decoder is stateful: the same encoder frames produce different tokens depending on decoder history, so overlap text diverges.
3. **Encoder-frame concatenation** — encode chunks separately, concatenate encoder outputs, run one decoder pass. Cleanest merge but memory scales with total audio length (350 MB for 1 hour at fp16).

We went with approach 1. The TDT decoder's LSTM state makes approach 2 unreliable, and approach 3's memory cost is prohibitive for multi-hour files.

### Implementation

`find_silence_splits()` scans for the lowest-energy 50ms window in a ±15s search region around each ~100s boundary. It's a simple sum-of-squares energy metric — no spectral analysis or external VAD model. Since it only compares relative energy (not thresholding), background noise doesn't affect split quality.

Parameters:
- Target chunk: ~100s (leaves 20s margin under the 120s encoder limit)
- Search radius: ±15s around each boundary
- Minimum chunk: 20s (prevents degenerate tiny chunks)
- Energy window: 800 samples (50ms at 16kHz), 50% overlap for accuracy
- Fallback: hard cut at 120s if no search room exists

The chunked `transcribe()` calls `transcribe_single()` per chunk and accumulates timing. A `ChunkCallback` allows the CLI to show a progress bar on stderr. Audio under 120s takes the existing fast path unchanged.

### Results

Tested on a 1h43m recording (6225s, 63 chunks):

```
chunked: 63 chunks from 6225.5s audio
6225.5s audio, 4261.2ms (mel=342.9 enc=2450.8 dec=1442.7), 1461x RTFx
```

1h43m transcribed in 4.3 seconds. Split points land at natural pauses — no mid-word cuts observed. The text concatenation with space separators produces clean, readable output.

---

## Silence Trimming: Fixing Mel Normalization Corruption

### The problem

The mel spectrogram normalization computes per-channel mean and variance over all frames in the audio. When audio contains long stretches of silence (e.g., from the live preview accumulating dead air, or a silence-padded upload), these statistics get dominated by silence frames. The speech features are distorted, and the model produces empty output or hallucinates text that isn't in the audio.

### Discovery

Noticed during live preview testing: the web UI sends the full accumulated recording to `/transcribe` every 640ms. After the user says a short phrase and pauses, the audio grows with trailing silence. The model returns empty strings or unstable text.

Built test WAVs with 1 second of real speech followed by varying amounts of digital silence:

```
1s speech + 0s silence:  "He hoped"              (correct)
1s speech + 1s silence:  "He hoped"              (correct)
1s speech + 4s silence:  ""                       (EMPTY — speech lost)
1s speech + 9s silence:  "He hoped to be able..." (HALLUCINATION)
```

The 5s case consistently produces empty output. The 10s case consistently hallucinates — the model invents plausible-sounding text that wasn't in the audio. Both are deterministic (3/3 trials identical).

Tested silence position to isolate the cause:

```
                          5s total    10s total
speech then silence:      (empty)     hallucination
silence then speech:      hallucin.   hallucination
silence, speech, silence: "He hoped"  "He hoped"
```

Centered speech works because the normalization statistics happen to be less destructive when silence is symmetric. But the root cause is the same: per-feature normalization over the full utterance, as designed by NeMo's `AudioToMelSpectrogramPreprocessor`, assumes the audio is predominantly speech. When it's not, the statistics are wrong.

### Approaches considered

1. **Normalize only over non-silent frames (masking)** — Compute per-frame energy, create a mask, modify `mel_normalize` to skip silent frames in the statistics. Preserves all frames but adds overhead: extra kernel launch, mask reads, warp divergence on GPU. Doesn't save any compute — all frames still go through FFT, mel, and the encoder.

2. **Trim silence from the raw audio before mel** — Detect long silent runs, remove them, feed shorter audio to the pipeline. Saves work at every stage: CPU preemphasis, windowing, GPU memcpy, FFT, mel, normalization, AND encoder (where attention is O(T^2) in frame count). Simpler, faster, and directly fixes the normalization.

Approach 2 wins on every axis. The only cost is a scan over the raw audio computing per-window energy, which is ~0.1ms for 120s audio — negligible against the 5-15ms mel pipeline.

### Implementation

`trim_silence()` in `Pipeline`, called at the top of `transcribe_single()` before `mel.compute()`:

1. Scan raw audio in HOP-sized windows (160 samples = 10ms, matching mel frame rate)
2. Compute per-window energy (sum of squares) inline — no separate energy array
3. Track consecutive silent window runs (energy < 1e-3 threshold)
4. If a run reaches 300 windows (3 seconds), record it as a trim range, keeping 15 windows (0.15s) of margin at each edge
5. If any trims found, rebuild audio with bulk copies between trim ranges

Key parameters:
- **Energy threshold (1e-3):** Noise floor across LibriSpeech and Earnings22 datasets peaks at ~5e-4 per window. Quiet speech p5 starts at ~1e-3. Clear gap — no risk of trimming speech.
- **Minimum run (300 windows = 3s):** Natural speech pauses are 0.05–2s. A 3s run of silence is dead air, not a pause.
- **Margin (15 windows = 0.15s):** Mel uses 512-sample windows with 160 hop (~3 windows of overlap). 15 gives comfortable margin for window edges.

Common case (clean speech): single pass over the audio, no allocations, returns empty vector, original buffer used unchanged. The `trims` vector is only allocated when a qualifying run is actually found.

### Results

Before/after on silence-padded test files (FP8 backend):

```
                    before              after
1s speech + 4s:     ""                  "He hoped"
1s speech + 9s:     hallucination       "He hoped"
clean 10.4s:        correct             correct (identical)
```

Before/after benchmark (FP8, same session, back-to-back):

```
              WER old   WER new   Time old   Time new
librispeech   1.46%     1.46%     769ms      768ms
earnings22    10.93%    10.93%    240ms      242ms
long          1.80%     1.78%     4.33s      4.29s
difficult     16.54%    16.54%    386ms      389ms
Total                             5.72s      5.69s
```

WER identical. Timing within noise. The trim doesn't trigger on clean benchmark files — zero overhead on the common path.

## Decoder Hallucination Fix: Emission Cap 10 → 2

### The problem

Short audio clips (1-2s, extracted from longer files) sometimes produced hallucinated text — the model generating loops like "the first time the first time was the first time" with all tokens pinned to the same encoder frame.

### Root cause

The TDT decoder predicts a duration (step) alongside each token. When `step=0`, it stays on the same encoder frame and predicts again. A safety cap (`emitted >= 10`) limited same-frame emissions to 10 before forcing advancement.

On short clips, trailing encoder frames (past the end of real speech) contain meaningless activations. The decoder confidently predicted non-blank tokens with `step=0` at these frames, emitting up to 10 garbage tokens per frame before the cap kicked in. Over ~20 trailing frames, that's up to 200 hallucinated tokens.

### Discovery

Observed during timestamp work: extracting a 1.8s clip and transcribing it produced `"On the sixth of April, the first time the first time was the first time"`. The `--timestamps` output showed all hallucinated tokens pinned to frame 1360ms — the decoder was stuck emitting at a single frame.

### Fix

Checked max tokens per frame across normal transcriptions of 140+ files: always exactly 1. Lowered the cap from `emitted >= 10` to `emitted >= 2`. Verified: hallucination eliminated, normal transcription unchanged across all benchmark files.

### Why not beam search?

Beam search wouldn't help here. The model is confidently wrong on trailing frames (high logits for garbage tokens), so multiple beams would just produce multiple garbage hypotheses. The emission cap is a cheaper, more targeted fix.

---

## Library target: `namespace paraketto` + `paraketto.h`

Paraketto needs to be embeddable as a static library in the [orchestrator](../orchestrator/) project, which links both paraketto (STT) and rokoko (TTS) into a single binary. Both projects define `struct Weights`, `CUDA_CHECK`, and other common names — linking them together without namespaces would produce symbol collisions.

### Changes

1. **Namespace wrapping**: Every header (`common.h`, `model_defs.h`, `conformer.h`, `conformer_fp8.h`, `kernels.h`, `kernels_fp8.h`, `gemm.h`, `cutlass_gemm.h`, `wav.h`, `mel.h`, `vocab.h`) now wraps its content in `namespace paraketto { }`. The `CUDA_CHECK` and `CUBLAS_CHECK` macros stay global (macros are namespace-agnostic anyway).

2. **Source files**: All `.cpp` and `.cu` files add either `using namespace paraketto;` (for files with only class member definitions, like `conformer.cpp` and `weights.cpp`) or `namespace paraketto { }` wrapping (for files with free function definitions, like `kernels.cu` and `cutlass_gemm.cu`). The distinction matters because of C++ name lookup rules — `using namespace` lets you *find* names but doesn't place *definitions* into the namespace.

3. **`paraketto.h`**: New public header that includes all necessary internal headers and defines the `Pipeline` struct (previously inline in `paraketto_cuda.cpp`). This is the single include for embedding: `#include "paraketto.h"` gives you `paraketto::Pipeline`, `paraketto::Weights::prefetch()`, `paraketto::read_wav()`, etc.

4. **`server.h`**: Uses `using namespace paraketto;` rather than namespace wrapping, because its template functions need non-dependent name lookup to resolve `read_wav_from_memory()` and `json_escape()` during first-phase template parsing. This is a GCC two-phase lookup constraint.

### Verification

All three build variants (CUTLASS FP16, cuBLAS FP16, FP8) compile and produce identical transcription output. Full benchmark unchanged:

```
librispeech: WER=1.46%, 1185x RTFx
earnings22:  WER=10.93%, 1067x RTFx
long:        WER=1.79%, 1396x RTFx
difficult:   WER=16.54%, 1305x RTFx
```

---

## Deterministic mel filterbank: fixing run-to-run non-determinism

### The problem

WER benchmarks showed ~30/240 utterances producing different transcriptions between consecutive runs on the same server process. This made it impossible to reliably measure the FP8 CUTLASS vs cublasLt WER gap — the ±0.3pp noise band was larger than the differences we were trying to measure.

### Investigation

Initial hypothesis was stale buffer contamination in server mode: different-length requests leave residual data in aliased GPU buffers, and some kernel reads beyond `T` into stale data from a prior request. Zeroing the aliased scratch region at the start of `encode_gpu()` fixed 5/34 diffs, but 29 remained.

The breakthrough was discovering that the CMake build had `CMAKE_CUDA_ARCHITECTURES=75` (Turing) instead of 120 (Blackwell). CUTLASS SM80 MMA templates compiled for SM75 have no tensor core specialization — they fall through to a "not implemented" host-side stub. The FP16 CUTLASS GEMMs were silently producing garbage. Previous determinism tests on this binary were meaningless.

After fixing the CMake arch to SM120 and rebuilding, even a **single file run in CLI mode** was non-deterministic — 4 different hashes out of 5 runs. This ruled out cross-request buffer contamination entirely.

### Root cause

The mel spectrogram kernel (`fft512_mel_log_kernel`) accumulates 504 filterbank entries into 128 mel bins using `atomicAdd` in shared memory:

```cuda
// Old: scatter with atomicAdd — non-deterministic
int fb_start = tid * N_MEL_FB_ENTRIES / 256;
int fb_end = (tid + 1) * N_MEL_FB_ENTRIES / 256;
for (int i = fb_start; i < fb_end; i++) {
    MelFBEntry e = c_mel_fb[i];
    atomicAdd(&si[e.mel], sr[e.freq] * e.weight);
}
```

Multiple threads (from different warps in the same block) atomicAdd to the same `si[mel]` location. Warp scheduling varies between runs, so the floating-point additions accumulate in different orders. Since FP32 addition is non-associative, different orderings produce different results. A 1 ULP difference in one mel bin cascades through 24 conformer blocks into different transcriptions.

### Fix

Replaced the scatter+atomicAdd with a deterministic gather pattern. At init time, the filterbank entries are sorted by mel bin into a CSR-style layout (offset table + sorted entries). In the kernel, each of the first 128 threads gathers its mel bin's entries in fixed order:

```cuda
// New: deterministic gather — one thread per mel bin
if (tid < N_MELS) {
    float acc = 0.0f;
    int start = c_mel_offsets[tid];
    int end   = c_mel_offsets[tid + 1];
    for (int i = start; i < end; i++) {
        MelFBEntry e = c_mel_fb_by_mel[i];
        acc += sr[e.freq] * e.weight;
    }
    si[tid] = acc;
}
```

Each mel bin has 1-12 entries (avg 3.9), so the per-thread loop is short. No atomics, no ordering dependency, fully deterministic.

### Performance impact

Mel kernel: +1.8ms on short audio (9s), +3ms on long audio (119s). The gather uses 128 of 256 threads (vs all 256 in the scatter), but mel is a small fraction of total latency:

| Audio   | Before (mel) | After (mel)  | Total before | Total after |
|---------|-------------|-------------|-------------|------------|
| 9s      | 3.4ms       | 5.2ms       | 10.0ms      | 12.3ms     |
| 119s    | 44.0ms      | 47.0ms      | 88.9ms      | 92.4ms     |

Full benchmark RTFx unchanged (1277x → 1273x).

### WER results — now reliable

With deterministic mel, WER is now perfectly reproducible across runs:

| Dataset     | FP16 CUTLASS | FP8 CUTLASS | Delta   |
|-------------|-------------|-------------|---------|
| librispeech | 1.38%       | 1.51%       | +0.13pp |
| earnings22  | 11.37%      | 10.78%      | -0.59pp |
| long        | 1.63%       | 1.82%       | +0.19pp |
| difficult   | 20.91%      | 16.37%      | -4.54pp |

FP8 is better on earnings22 (-0.59pp) and dramatically better on difficult (-4.54pp). The "regression" we were chasing was noise from the non-deterministic mel kernel. FP8 quantization actually helps on noisy/accented audio — likely because it acts as a regularizer, dampening outlier activations that cause errors in FP16.

### Optimizations

**2 threads per mel bin.** The initial gather used 128 of 256 threads (one per mel bin), leaving half idle. Splitting each bin's entries across 2 threads (contiguous halves, then a single reduce-add) uses all 256 threads and recovered the mel throughput lost by the determinism fix — mel is now 2x faster than the original atomicAdd version on long audio (20ms vs 44ms).

**Dead field elimination.** The device-side constant memory array previously stored the full `MelFBEntry {freq, mel, weight}` (8 bytes), but the gather kernel never reads `mel` — the thread ID already encodes which bin it's accumulating. Introduced `MelGatherEntry {freq, weight}` (6 bytes, padded to 8) for the GPU, keeping the original struct for the host-side API.

**XOR bank-conflict-free shared memory.** The 512-point FFT butterfly writes to indices `a` and `b = a + half_size`. When `half_size >= 32` (stages 5-8), both indices land on the same shared memory bank, causing 3-way average store conflicts. ncu measured 79,588 excess wavefronts — 54% of all shared memory traffic was wasted on conflict replays.

Attempted fix #1: padding (`sr[528]` with `i + (i >> 5)` indexing). Eliminated store conflicts but the extra shared memory and per-access ADD instruction overhead canceled the gains — net wall-clock improvement was zero.

Attempted fix #2: XOR permutation (`i ^ (i >> 5)`). Same conflict elimination as padding but no extra storage — the XOR is a bijection on [0,512), so the array stays at 512 elements. Same instruction cost (SHR+XOR vs SHR+ADD) but without inflating shared memory. Excess wavefronts dropped from 79,588 (54%) to 27,977 (29%). The remaining conflicts are from the mel filterbank's data-dependent `sr[freq]` reads — adjacent mel bins share overlapping frequency ranges, causing unavoidable bank conflicts regardless of index remapping.

ncu profiling summary:

| Metric | Original | XOR |
|--------|----------|-----|
| Excess wavefronts | 79,588 (54%) | 27,977 (29%) |
| Cycles/launch (101 frames) | 19,255 | 18,955 |
| Store conflicts (avg n-way) | 3.0 | 1.5 |
| Load conflicts (avg n-way) | 1.5 | 1.4 |

### Lessons

1. Always verify your build arch matches your GPU. Silent fallbacks in template-heavy libraries (CUTLASS) can produce garbage without any error.
2. Non-determinism in GPU code almost always comes from reduction order in parallel operations (atomicAdd, parallel reductions). If your code is non-deterministic, grep for `atomicAdd` first.
3. The CMake `native` arch detection didn't work because it defaulted to SM75 instead of SM120. Hardcode the arch in CI/build scripts.
4. "Single-digit nanoseconds" is not a measurement. Profile before dismissing — the bank conflicts turned out to be 54% of shared memory traffic, not negligible.

## V3 FP8 calibration and the silence trimmer bug

### The problem

V3 multilingual FP8 inference produced catastrophically bad output: german WER 22% (vs 9% expected), french 32% (vs 6% expected). Some French clips were truncated to single words ("Poussé." instead of two full sentences). The same clips worked correctly on older builds.

### Two bugs, one symptom

**Bug 1: Wrong FP8 activation scales.** The FP8 path uses per-tensor static quantization with 218 baked activation scales — one per GEMM site in the conformer. These scales were calibrated on V2 (English-only) weights using a LibriSpeech reference utterance. V3 (multilingual, 25 EU languages) has fundamentally different weight distributions: the subsampling layer produces activations ~100x larger than V2 (absmax ~700 vs ~4). Using V2 scales for V3 caused severe quantization clipping throughout the encoder.

**Bug 2: Silence trimmer eating quiet speech.** The mel pipeline trims runs of 3+ seconds of consecutive "silent" frames to prevent mel normalization corruption on silence-padded audio. The energy threshold was set to 0.1 per window (sum of squared samples over 160 samples at 16kHz). FLEURS test clips are recorded at low volume — french-0002 has median per-window energy of 0.0006, 150x below the threshold. The trimmer classified 99% of windows as "silent" and removed 5-7 seconds of actual speech from 8-second clips. This affected all backends (FP16 and FP8) and explained why the same clips worked on pre-trimmer builds.

### Investigation

The initial assumption was that the FP8 weights or scales were broken. After calibrating V3-specific scales (temporarily replacing `quantize_fp8_static` with `quantize_absmax_fp16_to_fp8` at all 218 sites, running 16 multilingual utterances, taking element-wise max), german WER improved from 22% to 15% — but french stayed at 32%.

Building the FP16 CUTLASS binary to get a baseline revealed french was also 32% on FP16. This eliminated FP8 quantization as the cause and pointed to a shared code path. Git bisect identified the regression window: commit `9473856` ("Add long audio chunking") through `b48aba0` ("Fuse silence trimming into mel pipeline"). The silence trimmer was the culprit.

Energy analysis of the broken clips confirmed the root cause:

```
french-0002: 822 windows, 816 below threshold 0.1 (99%)
             Silent run: start=102 len=546 (5.5s of 8.2s trimmed)
french-0004: 756 windows, 753 below threshold 0.1 (99%)
             Silent runs: 4.1s + 3.4s trimmed (7.5s of 7.6s)
```

### The fixes

**Silence threshold: 0.1 → 1e-4.** The threshold now only catches near-digital-silence (zero-padding, dead mic). Quiet speech (RMS ~0.01-0.05) is never touched. Verified that the original use case (1s speech + 9s digital silence) still triggers trimming correctly at the new threshold.

**V3 activation scales: multi-utterance calibration.** Calibrated on 16 utterances (1 English + 5 German + 5 Italian + 5 French) with the fixed mel pipeline. For each utterance, temporarily used `quantize_absmax_fp16_to_fp8` (which computes absmax and derives the scale) instead of `quantize_fp8_static` (which reads a pre-baked scale). Took element-wise max across all utterances to ensure no clip causes saturation. Added `FP8_BAKED_ACT_SCALES_V3[218]` alongside the existing V2 array, selected at init based on `w->config.version`.

### Results

| | German | Italian | French |
|---|---|---|---|
| FP16 CUTLASS | 7.81% | 3.81% | 4.19% |
| FP8 CUTLASS (V3 scales) | 8.17% | 3.81% | 4.77% |
| Previous (broken) | 22.31% | 4.83% | 32.25% |

FP8 within 0.6% of FP16 across all languages. Both better than the old README numbers (9.18%, 4.83%, 6.29%).

### Lessons

1. When FP8 WER is bad, check FP16 first. If both are bad, the problem isn't quantization.
2. Energy-based silence detection needs a threshold relative to the signal, not an absolute constant. A threshold that works for studio recordings will destroy quiet field recordings.
3. Multi-utterance calibration with element-wise max is essential for multilingual models — single-utterance calibration misses activation ranges that other languages exercise.
4. Bugs compound: the wrong FP8 scales would have been caught earlier if the silence trimmer hadn't been independently corrupting the same test clips.

## V3 FP8 empty transcriptions from scale saturation

### The problem

The previous entry declared V3 FP8 fixed: german 8.17%, italian 3.81%, french 4.77%. Those numbers were not reproducible. The committed README, built from the same code, records 9.18% / 4.83% / 6.29% — a 1 to 1.5 point disagreement for one binary and one set of scales. That disagreement was the unfixed bug, not measurement noise.

On real audio the symptom was blunt. Running V3 FP8 over Common Voice, about a fifth of German and French clips returned an empty string. The clips were ordinary speech — a 6.1-second German clip at rms 0.065 returned nothing. FP16 transcribed every one of them correctly, several to an exact match.

### Ruling things out

The recent work on the silence trimmer made it the first suspect, but it was the wrong one. FP16 runs the same trimmer and scores 2.4% on the same clips; the failing clips are high-energy speech, not silence. So the trimmer was not eating them.

The next several hypotheses failed too, and each failure narrowed the space:

- **Short utterances.** Plausible, since the empties skewed short. But short English clips transcribe fine on V3 FP8, and concatenating six failing German clips into one 27-second file still returned empty. Length was not the variable.
- **Language.** English Common Voice clips also emptied — one outright, one truncated mid-sentence — so it was not specific to German and French.
- **Audio level.** The failing German clips were loud (rms 0.07) and the failing English clips were quiet (rms 0.03); librispeech is as loud as the loud failures and never fails. No level threshold explained it.

What did reproduce cleanly: FP16 and cuBLAS transcribed every failing clip correctly, and only the FP8 build collapsed. The bug lived in the FP8 path.

### The bug moved when observed

Instrumenting the FP8 encoder made the bug disappear. Adding a per-site readback — a `cudaStreamSynchronize` and a device-to-host copy at each activation site — turned the empty clips correct. So did `CUDA_LAUNCH_BLOCKING=1` with no code change. So did a plain rebuild: after the instrumented binary was reverted and recompiled, the normal build also transcribed the previously-empty clips, until the source was reverted and rebuilt once more, at which point the empties returned. The full Common Voice sample went from 40% German WER with six empties to 1.82% with zero, from a recompile alone.

`compute-sanitizer` found nothing: `initcheck`, `synccheck`, and `racecheck` all reported zero errors, and running under any of them also masked the bug. That rules out uninitialized global memory, barrier misuse, and shared-memory races. A fault that survives none of those tools and shifts with any change to instruction scheduling is not a race — it is sensitivity to floating-point accumulation order, which is legal and invisible to the sanitizers.

### Measuring an invariant instead

Because the empty output self-masked under observation, the fix came from measuring a stable quantity rather than catching the collapse in the act. Each FP8 GEMM quantizes its input activation against a baked per-site scale, where `scale = calibrated_amax / 448` and 448 is the E4M3 maximum. If a live activation exceeds `scale × 448`, it clamps to the FP8 ceiling. Instrumenting the pre-quant activation at all 218 sites, before the added syncs masked the run, showed 31 sites saturating on a failing clip — `sat = amax / (scale × 448)` up to 2.5 — against 9 on a passing clip.

Comparing the baked V3 scales against the element-wise max over a broad audio set made the cause concrete: 179 of 218 sites had scales below the real-audio amax, and the two early convolution sites were the worst — `b1.conv_dw` was 6.7x too small, `b2.conv_dw` 5.1x. Those scales trace back to the previous entry's calibration: 16 clean utterances, later narrowed toward a single reference in commit 18156a5, which never exercised the activation ranges field recordings hit.

That is the whole mechanism. The scales were tight enough that ordinary audio pushed sites to the edge of the FP8 range; nondeterministic accumulation order — the same class of effect fixed earlier in the mel kernel, commit 8c38706 — tipped borderline sites over on some builds and clips; the corruption cascaded through the residual stream until the TDT decoder emitted only blanks, which detokenizes to an empty string. Any change to timing reshuffled the rounding and hid it.

### The fix

Restore the calibration pass and give it headroom. Commit 4a3acb7 had removed the runtime scale emission and baked the numbers into source, so the first step was to add a `PARAKETTO_CALIB`-gated mode back to `encode_gpu` that records per-site activation amax and prints a `SCALES:` line. It is a single branch when disabled, and the per-clip host copy runs only during calibration; an A/B on the English benchmark showed no measurable change (±0.5%, run-to-run noise).

`calibrate_v3_scales.py` then calibrates over 162 clips spanning Common Voice (the distribution that triggered the bug), FLEURS, librispeech, and the difficult set, takes the element-wise max, and multiplies by a 1.5x headroom factor. The headroom is the point: with a bare max, the worst clip sits at `sat = 1.0` and rounding can still tip it; at 1.5x the worst real-audio site sits near 0.67.

### Validation

The fix was checked at scale, because the bug had hidden on small sets — FLEURS, 50 studio clips per language, showed 9% German rather than 40% and never surfaced the empties. Streaming the full clean Common Voice test set through the fixed FP8 build:

| Language | Clips | Empties |
|---|---|---|
| German | 13,543 | 0 |
| Italian | 12,298 | 0 |
| French | 13,077 | 7 |
| Total | 38,918 | 7 (0.018%) |

The seven French empties are empty on FP16 as well: three are digital silence (rms 0.0000, a reference text with no audio), the rest near-silent or a clip both engines reject. None are the scales bug. FLEURS improved to 7.90 / 3.90 / 4.84 and now matches FP16 within 0.3 point. English V2 is byte-identical — its scales were untouched — and unchanged in speed.

### What to know next time

1. "Fixed" means reproducible. The previous entry's 8.17 / 3.81 / 4.77 disagreed with the README's 9.18 / 4.83 / 6.29 for the same code. Two numbers for one binary is not a rounding difference; it is a bug not yet found.
2. A fault that vanishes under `CUDA_LAUNCH_BLOCKING`, a recompile, and every `compute-sanitizer` tool is sensitivity to accumulation order, not a race. Stop trying to catch it live and measure the invariant it perturbs — here, activation amax against the quantization scale.
3. FP8 calibration needs headroom and a calibration set that matches deployment. Element-wise max over 16 clean clips left 82% of sites under-scaled; the max is the floor, not the target.
4. Small evaluation sets hide tail bugs. The empties were invisible on 50-clip FLEURS and obvious on 13k-clip Common Voice. Validate rare failures at a scale where "rare" still produces counts.
5. Two claims raised while chasing this did not survive measurement: FP8 is only ~2-3% faster than FP16 at batch-1 (the decoder and mel front-end run the same precision in both builds), and FP8 does not hallucinate more than FP16 — measured insertion rates are equal on clean audio and lower on hard audio. FP8's real advantage here is footprint, ~1.16 GB against ~1.85 GB.

## Build onboarding fixes and a shared CudaModelBase for FP16/FP8

### A review, then a broken first impression

A structural review of the repo turned up one finding that outranked the rest: a fresh clone could not build. `make paraketto.cuda` needs `third_party/cutlass/`, which existed only as an untracked local clone. The README never said to fetch it — worse, the acknowledgments claimed it was "used as a git submodule," which was false; only llama.cpp was in `.gitmodules`. The only accurate hint was a comment in `.gitignore`. The fix was to make the claim true: the existing clone (NVIDIA main, `49e54f2`, clean) was registered as a pinned submodule, the README quick start now says `git clone --recurse-submodules`, and the Makefile prints a one-line "submodule missing, run `git submodule update --init`" error instead of a wall of nvcc include failures.

Two more onboarding lies: the README promised "Ampere or newer" while every nvcc rule hardcoded `-arch=sm_120` (Blackwell), and `CUDA_HOME` was pinned to `/usr/local/cuda-13.1`. The arch is now detected from `nvidia-smi` (`ARCH ?= sm_<compute_cap>`, overridable), FP8 keeps `sm_120a`. The `CUDA_HOME` detection went wrong on the first attempt: preferring `nvcc` from PATH silently selected CUDA 12.9 on this machine (the `/usr/local/cuda` symlink) over the 13.1 the project had pinned, and linking freshly-built 12.9 objects against stale 13.1 objects produced LTO ODR warnings across the CUDA headers. The order is now: newest `/usr/local/cuda-*`, then PATH, then `/usr/local/cuda`.

### The CMake build had never worked

CMakeLists.txt was a second, quietly drifting build path: no `BACKEND_NAME` (the server's `/info` reported "unknown backend"), a cuBLAS link on the FP8 config although `conformer_fp8.cpp` states "No cuBLAS or cublasLt dependency," and no documented purpose. Fixing those exposed the real bug: a fresh CMake build compiled, linked, and then crashed at runtime with CUTLASS `arch::Mma ... not implemented`. The cache showed `CMAKE_CUDA_ARCHITECTURES:STRING=75`. The `set(CMAKE_CUDA_ARCHITECTURES native)` fallback sat *after* `project()`, so CUDA compiler detection had already cached its own sm_75 default and the fallback never applied — every CMake binary ever produced by this file targeted Turing. The set() now precedes project(), and the CMake build transcribes correctly. Its role is documented in the file header and README: library embedding (`paraketto_lib`); the Makefile stays canonical.

### One mechanism for selecting the FP8 model

The FP8 build selected its `CudaModel` by force-including `conformer_fp8.h` (`-include` flag) with a deliberately reused `CONFORMER_H_` guard, so the later `#include "conformer.h"` became a no-op. CMake meanwhile passed `-DPARAKETTO_FP8` and relied on an `#ifdef` in `paraketto.h`. Two mechanisms, one job. Since the `#ifdef` path already existed, the Makefile now uses it too, and the guard trick is demoted to a backstop.

### Deduplicating the two CudaModels

The costlier duplication was structural. `conformer_fp8.h` repeated ~50 buffer-field declarations from `conformer.h`; `conformer_fp8.cpp` repeated the ~150-line pool sizing/carving block and the three decoder methods nearly verbatim. The variants had already drifted: FP16 allocated a `q` buffer that nothing reads (dead since the fused split-transpose kernel; ~3 MB at max audio length), FP8 had dropped it, and FP8's header declared a `qkv_w` array it never used.

The refactor extracts `CudaModelBase` (`conformer_base.h/.cpp`): shared fields, `common_pool_bytes()`/`carve_common_pool()`, and the TDT decoder implemented once against the `gemm.h` interface. The decoder sharing costs nothing because `cutlass_gemm.cu` already implements `gemm.h` as one-line wrappers over the `cutlass_gemm_*` entry points the FP8 decoder was calling directly — same code path, spelled once. Each variant keeps its own `init` tail and `encode_gpu`; the FP8 conformer loop with its fused quantization kernels stays separate on purpose, since forcing it through a shared template would obscure a hand-tuned path. `weights.cpp` also stopped including `conformer.h` (it only uses `Weights`/`ModelConfig`), which removes a latent ODR violation in FP8 builds where `weights.o` saw the FP16 struct while everything else saw the FP8 one. Net: 584 lines deleted, 321 added in the base.

### Verification

Transcripts were captured before the refactor (three English clips per backend, German and Italian on V3) and compared after: byte-identical for CUTLASS FP16, FP8, and FP8 V3. The cuBLAS "baseline" turned out to be error text — that binary had been deleted by an earlier `make clean` and never rebuilt — so its check is weaker: post-refactor output matches the CUTLASS transcripts exactly, which is the expected text. `bench_regression.py` against the July baselines showed RTFx deltas of −0.1% to +1.0% across all datasets and backends, all p ≥ 0.4. Decode time is unchanged (2.2–2.3 ms on the 7 s test clip). One WER flag appeared and traced to the baseline being older than the mel determinism fix (8c38706), not to this change — the baseline had run-to-run WER variance (±0.02) that the deterministic kernel no longer has, and current WER matches the committed README exactly.

## bench_regression: degenerate t-tests and clock drift

### Two false FAILs from one question

Checking whether the CudaModelBase refactor was performance-neutral produced two FAIL verdicts from `bench_regression.py`, both wrong, each wrong in its own way.

The first: FP8 earnings22 flagged `delta=+0.00pp p=0.000`. At full precision the current WER was `11.816838995568684` against a baseline of `11.816838995568682` — a difference of 1.78e-15, one float ULP of summation-order noise, from identical transcripts. The script had a NaN guard (`p_val = 1.0 if delta == 0 else 0.0`), but it never fired, and the first fix attempt — widening that guard — failed for an instructive reason: with zero variance on both sides and a nonzero mean difference, the t statistic is not NaN but *infinite*, so `ttest_ind` returns p = 0.0 exactly. The guard now triggers on the degenerate condition itself (`b_std == 0 and c_std == 0`, or NaN) and decides by epsilon: deltas under 1e-6pp pass. The margin is provable, not chosen by feel — the smallest WER change any dataset can physically produce is one word edit, which is 100/14921 = 0.0067pp on `long` and 0.14pp on earnings22 (698 reference words), so the epsilon sits 6,700× below the smallest real signal and ~9 orders above the noise it filters.

The second: comparing a binary against a baseline saved *minutes earlier from that same binary* failed RTFx at −0.9% (p=0.006). The harness's session design assumes session means are independent replicates, but all five sessions of one invocation run back-to-back and share GPU clock and thermal state. Within-invocation variance is ±0.3 RTFx; between-invocation drift on identical code measured 0.5–1.1%. The t-test sees a tiny σ and calls a 1% shift significant — a test with a near-certain false-positive rate in the sub-1% band, on unchanged code.

### The fix and its honest cost

WER got the epsilon above. RTFx got a practical-significance floor: `--min-rtfx-drop` (default 2%, about 2× the observed same-code drift). A change fails only if it is statistically significant *and* exceeds the floor; significant changes below it print as `DRIFT` with the delta and p-value, visible but non-fatal.

The floor is a real sensitivity reduction and worth stating plainly: a true 1.5% regression no longer hard-fails. But the old behavior was not sensitivity — a verdict that fires on identical code carries no information at that magnitude. Detecting sub-2% changes on this hardware would require a different design (interleaved A/B invocations of both binaries so drift hits both arms), not a lower threshold.

### Falsification, then fresh baselines

Both fixes were tested by injection rather than by rerunning until green. Adding exactly one word error on `long` — the smallest real regression the suite can express — still fails (`delta=+0.01pp p=0.000`). A synthetic −2.5% RTFx drop fails; −1.0% prints DRIFT. A clean same-binary compare now passes with the drift labeled.

The three baselines were regenerated (5 sessions × 3 runs each) from current binaries; the old ones predated the mel determinism fix and carried nondeterministic WER variance that no current build can reproduce. Numbers match the committed README: difficult at 20.99 / 21.07 / 16.46% WER for cuda / cublas / fp8.

### What to know next time

1. `ttest_ind` on zero-variance samples returns p = 0.0 for *any* mean difference, including 1e-15. Guard the condition, not the NaN.
2. Sessions inside one invocation are not independent samples of machine state. If the baseline and the comparison run in different invocations, ~1% RTFx drift is the noise floor regardless of how tight the within-run σ looks.
3. When a regression gate misfires, fix it and then try to make it fire on a real injected regression. A gate that was only ever seen passing proves nothing.

## Parakeet Ultra FP16 conversion and comparison (2026-10-27)

Moondream's Ultra checkpoint retains V3's 24-block FastConformer, 640-wide
two-layer LSTM, 8,193-token vocabulary including blank, and five TDT durations.
Its 8,192 text tokens match our compiled V3 vocabulary exactly after decoding
C++ UTF-8 escapes and replacing the SentencePiece space marker. The checkpoint
is Safetensors in the Transformers layout, so our existing ONNX exporter cannot
import it directly.

Added `scripts/export_ultra_weights.py` to convert that checkpoint without
PyTorch or NeMo. It checks model metadata, vocabulary, source tensor shapes,
finite values, and the full output tensor order against the existing exporter.
The conversion transposes linear weights, folds BatchNorm (epsilon 1e-5) into
each depthwise convolution, reorders LSTM gates from PyTorch IFGO to our ONNX
IOFG layout, and concatenates the two LSTM bias vectors. The converter writes
an atomic PRKT V3 FP16 file of 1,253,967,368 bytes. Independent numerical tests
exercise BatchNorm folding at padded convolution boundaries and recurrent LSTM
state evolution over six steps.

Source: `moondream/parakeet-ultra` revision
`73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b`. The downloaded Safetensors SHA-256
matches Hugging Face's LFS metadata:
`c9608f36d0ab956c14bfcc525479b0746b3b42a56f6949ec85c14eb7466717dc`.
Converted FP16 SHA-256:
`e75307d287c6c34a5a1811a8f50db518299c55a524ff37359a3b974982362dc4`.

No inference code changed. The auxiliary VAD head is omitted: Ultra uses our
existing silence splitting and decoder, including the two-symbol emission cap.
Our test therefore measures Ultra weights in paraketto, rather than reproducing
Photon's published pipeline. Ultra is FP16 only for now. FP16 needs no
calibration; a future Ultra FP8 path should calibrate its own 218 activation
scales on a diverse corpus and validate on held-out audio instead of assuming
that the original V3 scales remain suitable.

Added `tests/bench_weights.py` for sequential baseline/candidate runs with the
same binary, local audio, and existing English/multilingual WER normalizers.
It saves transcripts, per-clip timing, dataset WER, empty-output counts, server
metadata, and file checksums. The comparison used an idle RTX 5070 Ti with the
unchanged CUTLASS FP16 binary and the cached original V3 FP16 weights:

```bash
uv run python tests/bench_weights.py \
  --weights paraketto-ultra-fp16.bin \
  --baseline ~/.cache/paraketto/paraketto-v3-fp16.bin \
  --datasets librispeech earnings22 long difficult \
    fleurs_german fleurs_italian fleurs_french \
    cv_de_heldout cv_it_heldout cv_fr_heldout \
  --output scratch/ultra-benchmark.json
```

| Dataset | Clips | V3 FP16 WER | Ultra FP16 WER |
|---|---:|---:|---:|
| LibriSpeech | 100 | 1.94% | 1.64% |
| Earnings22 | 40 | 12.41% | 10.49% |
| Long audio | 50 | 1.92% | 1.78% |
| Difficult | 50 | 20.74% | 18.56% |
| FLEURS German | 347 | 6.99% | 6.43% |
| FLEURS Italian | 346 | 4.97% | 4.19% |
| FLEURS French | 332 | 6.95% | 6.63% |
| Common Voice German, held out | 25 | 0.46% | 0.46% |
| Common Voice Italian, held out | 25 | 2.90% | 2.49% |
| Common Voice French, held out | 25 | 3.77% | 3.77% |

Ultra improved eight dataset scores and tied two, with zero empty transcripts
for either model across 1,340 clips / 21,042 seconds of audio. Aggregate
inference took 18.27 s for V3 and 18.29 s for Ultra (1,152x vs 1,150x real time).
These are single warmed passes, not a statistical latency comparison. The
multilingual sets here use all locally available FLEURS clips, rather than the
50-per-language subset in the earlier V3 FP8 table. README now includes this
comparison and the download/conversion commands.

## Ultra FP8 with checkpoint-specific activation calibration (2026-10-27)

Converted Ultra's verified FP16 file with `scripts/generate_fp8_weights.py`.
The 657,338,260-byte output has our usual E4M3 encoder weights and FP16 decoder,
but format 2 would still select the baked original-V3 activation scales. Those
scales are checkpoint-dependent: one Ultra activation site reached 1.659 times
the old V3 allowance in the calibration corpus.

The existing calibration hook recorded activation maxima while continuing to
use the old static scales for inference. That can contaminate downstream
measurements through clipping. `PARAKETTO_CALIB=1` now dynamically requantizes
each FP8 GEMM's raw FP16 input with its own absmax and recomputes its scale
product before the GEMM. This replaces any fused FP8 output created with stale
scales. `PARAKETTO_CALIB=observe` retains the static path while recording ranges,
for diagnostics. Normal inference still uses the fused static path.

Added `scripts/calibrate_fp8.py`: 162 clips from ten local datasets, covering
Common Voice en/de/it/fr, FLEURS de/it/fr, LibriSpeech, earnings, and difficult
speech. The script skips the silence warmup, includes every real-audio chunk,
takes the per-site maximum over the corpus, and multiplies all 218 scales by
1.5. It records decoded-audio hashes so evaluation can exclude recordings even
when dataset copies use different filenames or WAV encodings.

PRKTFP8 format 3 embeds the 218 little-endian FP32 activation scales after the
unchanged format-2 weight payload. The calibrated Ultra file is 657,339,132
bytes, SHA-256 `2a08e9f963736433c3e43f2a2b3d8afac1413e6a63fc865dc2651b9556f9f200`.
The runtime validates the complete payload size and positive finite scales,
and `/info` reports whether scales are embedded or baked. Format-2 files retain
the original V2/V3 defaults. No global scale table is replaced when switching
between checkpoints, and no separate scale file is needed for inference.

The comparison harness now accepts separate baseline/candidate binaries and
`--exclude-calibration`. It removed 62 overlapping recordings from the previous
1,340-clip evaluation, leaving 1,278 clips / 20,408 seconds (5.67 hours).
Calibration used all 162 selected recordings; the other 100 calibration clips
were outside the evaluation manifests. Both Ultra backends produced zero empty
transcripts. WER was:

| Dataset | Clips | Ultra FP16 | Calibrated Ultra FP8 |
|---|---:|---:|---:|
| LibriSpeech | 88 | 1.76% | 1.91% |
| Earnings22 | 32 | 10.69% | 10.51% |
| Long audio | 50 | 1.78% | 1.81% |
| Difficult | 38 | 18.26% | 18.05% |
| FLEURS German | 337 | 6.39% | 6.30% |
| FLEURS Italian | 336 | 4.26% | 4.34% |
| FLEURS French | 322 | 6.69% | 6.77% |
| Common Voice German, held out | 25 | 0.46% | 0.46% |
| Common Voice Italian, held out | 25 | 2.49% | 2.49% |
| Common Voice French, held out | 25 | 3.77% | 3.77% |

FP8 worsened four sets by at most 0.151 percentage points, improved three, and
tied three. Aggregate inference was 17.54 s for FP16 and 17.45 s for FP8
(1,163x vs 1,169x real time), which does not establish a speed advantage from
these single warmed passes. The benefit measured here is memory: weights are
47.6% smaller, and post-warmup GPU memory use was 1,889 MiB vs 1,205 MiB on the
RTX 5070 Ti. Only English/German/Italian/French were validated. The auxiliary
VAD and decoding policy remain as in our FP16 Ultra test.

Artifacts: `scratch/ultra-fp8-calibration.json` contains scales and corpus hashes;
`scratch/ultra-fp8-benchmark.json` contains metrics, transcripts, binary/weight
checksums, and exclusions. Reproduction commands are in the README's Ultra FP8
section. The existing V2/V3 FP8 smoke-test transcripts stayed byte-identical
after the loader change, and the calibration unit checks cover chunk maxima,
warmup exclusion, invalid observations, and audio identity across encodings.
Integration checks also confirmed that deliberately changing all initial static
scales to 1,000 leaves dynamic-calibration observations and transcripts exactly
unchanged. The loader rejected truncated files and zero/NaN scale entries, and
the final FP8 executable's checksum matches the binary used for the benchmark.


## Keep main FP16-only and prune unused CUDA code (2026-10-27)

FP8 inference, Ultra calibration/conversion, and the isolated kernel experiments
are preserved on `fp8-ultra` at `a375d16`. The older `fp8` branch remains intact.
The experiments did not establish a transcription-speed advantage on the
RTX 5070 Ti, so main now keeps the CUTLASS and cuBLAS FP16 backends, including
V2, V3, and the Ultra converter. Historical FP8 entries above describe the
experimental branch; their reproduction commands belong on that branch.

Removed the FP8 encoder, kernels, loaders, format constants, calibration tools,
and benchmarks. Make and CMake now default to CUTLASS FP16, and the remaining
benchmark commands select an FP16 executable. `Pipeline::init` only takes
prefetched FP16 weights. The buffer pool, encoder, and decoder share one
`CudaModel`, with no FP8/FP16 inheritance or duplicate allocation layout.

The kernel audit removed the unused `im2col_2d_fp16` wrapper/device kernel and
`GemmNN_128x64_k32_s5` CUTLASS configuration. CUTLASS now implements `gemm.h`
directly, removing the duplicate `cutlass_*` API and forwarding wrappers.
All 24 remaining custom-kernel entry points have runtime callers, all 23
device kernels have launches, and all 14 CUTLASS configurations are dispatched.
The retained precision and dispatch choices are unchanged.

The audit also found a correctness bug: the cuBLAS fallback omitted bias when
cuBLASLt returned no algorithm. It now uses the existing `bias_add_fp16` kernel.
`make test-cublas-fallback` forces that condition through a linker wrapper and
checks NN/NT multiplication, with and without bias, including cached plans.

The FP16 exporters and legacy repacker now share `scripts/weight_format.py`
instead of duplicating the 625-name tensor order. The Ultra converter no
longer imports ONNX just to obtain layout helpers. Its output is byte-identical
to the existing Ultra file (SHA-256
`e75307d287c6c34a5a1811a8f50db518299c55a524ff37359a3b974982362dc4`).
Short weight headers are rejected before mapping; payload size is checked
before GPU allocation. The startup benchmark now evicts the actual cached
weight file rather than looking for a stale repository-local copy, and Make
tracks the public pipeline header so its changes trigger a rebuild.

Validation artifacts are under `scratch/fp16-cleanup/`; generated weights,
previous FP8 results, and captured operands remain local and untracked.

Validation on the RTX 5070 Ti:

- Both Make binaries and both CMake library/executable configurations build.
- All 5,840 before/after transcript comparisons are byte-identical: V2 on
  240 English clips, V3 on 1,340 English/de/it/fr clips, and Ultra on the same
  1,340 clips, each with CUTLASS and cuBLAS. WER and empty-output counts are
  unchanged within each backend.
- Six additional 166.8-second chunking comparisons (three checkpoints, both
  backends) are byte-identical. The standard long corpus reaches only 119.9 s,
  so it does not by itself exercise the >120 s splitting path.
- Both binaries reject six malformed-weight cases without crashing: empty,
  short header, bad magic, unsupported version, and truncated V2/V3 payloads.
- The forced cuBLAS fallback test fails on the original backend (missing bias)
  and passes after the fix, including repeated use of cached plans.
- The two Ultra numerical conversion tests pass. The shared tensor order
  matches both original 625-name definitions; synthetic v1 repacking and
  current V2/V3 no-op checks pass. All retained Python files compile.
- Five Ultra clips per CMake backend match the corresponding pre-cleanup
  CMake executable exactly. A one-comma difference between Make and CMake on
  the long smoke clip also occurs at `08ad095`; it is not introduced here.

The encoder and decoder operation sequences are unchanged. The full corpus
comparison uses the canonical Make builds; timings from this correctness run
are not a statistical performance comparison.

## Native Linux dictation app (2026-10-27)

Added an optional C++ desktop app using GTK 3, GStreamer, IBus, and libxdo.
It owns an Ultra FP16 server on an automatically selected loopback port, shows
readiness and live process VRAM, and retains recordings and transcripts with
playback, copying, and deletion. The web UI also keeps recordings in a stack
with a copy button; its history remains limited to the browser session.

The GNOME shortcut toggles recording while a floating level indicator shows
the destination without taking focus. IBus support is detected for the focused
field on each recording. A temporary engine commits Unicode text directly and
restores the previous engine; applications without a confirmed IBus field use
X11 clipboard paste. Native delivery guards field focus, while the fallback
can only guard the application window. A changed destination keeps the result
in history. The initial integration targets GNOME on X11.

IBus 1.5.29 can initially send legacy FocusIn before its asynchronous FocusId
query finishes. The integration reactivates the engine once through public
APIs and requires a real input context, rejecting the daemon's fake context.
Destroyed engines release their references, and cancellation restores the
previous engine even when activation was still pending.

The server now exposes `/status` with its PID and optional live NVML memory
statistics. Port zero selects a free port and emits a machine-readable ready
event. The app verifies the child PID, stops only its own server, and arranges
for that server to terminate if the app exits unexpectedly. A user launcher
and Ctrl+Alt+Space shortcut can be installed without root privileges.

[Speech Note](https://github.com/mkiol/dsnote) was the main mature reference for
desktop input integration; [Nerd Dictation](https://github.com/ideasman42/nerd-dictation)
also informed the separation of recording and text delivery. The app reuses
established native libraries and the existing HTTP server; no Python runtime
or code copied from those projects is included.

Validation: the Make desktop build and optional CMake target pass. Three
isolated integration tests cover recording/history, Unicode IBus delivery and
focus cancellation, and server startup failure/shutdown. A separate full
Ultra test fed recorded speech through GStreamer into a real GTK text field,
first with IBus and then with the field's input method disabled. Both inserted
exactly the persisted transcript, the overlay preserved focus, and quitting
stopped the owned server. Live server memory was 1,866 MiB on the RTX 5070 Ti.
Test sessions use private X11, D-Bus, IBus, and data directories; they do not
type into the user's desktop. Physical microphone capture remains a manual
check. Screenshots and end-to-end results are in `scratch/desktop-e2e/`.

### Fix recording transition and Ghostty/tmux input

Stopping a recording previously hid the overlay and immediately showed it
again for transcription. The same window now stays visible across that
transition; cancellation, short recordings, and submission errors still close
it explicitly.

Testing with Ghostty exposed a missed interaction: a global shortcut's keyboard
grab temporarily sends IBus focus to its fake context. The original guard
permanently rejected that as a destination change. Delivery now waits for the
same real input context to return, while a different real field or application
still invalidates the destination. The paste fallback also recognizes Ghostty
and uses its Ctrl+Shift+V binding.

The isolated Ghostty/tmux reproduction failed before the focus fix and receives
the expected Unicode text afterward, both through native IBus and through
clipboard paste with bracketed paste enabled. An X11 event trace confirms that
the recording overlay no longer unmaps during the stop transition. The desktop
integration tests also cover temporary focus loss and cancellation after moving
to another real field. These checks use a fixture server and a private display,
without typing into the live terminal or running GPU inference.

The recording overlay now puts elapsed time before the destination on its top
line, with the waveform and a circular cancel button below. Removed the
redundant listening label and shortcut instruction. The same compact layout
continues through transcription and delivery. Checked its appearance at 125%
text scaling and verified that shortcut-driven Ghostty/tmux insertion still
works without unmapping the overlay during the stop transition.

### Desktop layout, model lifecycle, and application names

Replaced the main window's custom theme and fixed text sizes with native GTK
controls, system typography, and a compact history list. Transcription text
comes first; timestamp, playback, copying, and an overflow menu share one footer.
The header and menus use standard themed widgets. Preferences provides the
idle timeout, a keep-loaded switch, and shortcut setup. The recording overlay
retains the requested timer/destination line and round cancel button.

The desktop app now opens without starting an inference process. Recording
starts the model in the background and queues audio until it is ready. After
five minutes without dictation, the app stops its owned server and releases
the complete CUDA allocation. The timeout is configurable and resets after
activity; recording, transcription, and pending delivery prevent eviction.
Load now, Unload now, and Retry are explicit controls. Keep loaded disables
automatic eviction between recordings, while manual unloading remains available.
Preferences persist beside the history directory in `preferences.ini`.

Load failures show a simple red message in the main window and dictation
overlay. Recording stops, captured audio is retained when long enough to save,
and startup diagnostics are written to the server log even when the weights
are missing. Errors remain dismissible without ending the app. Histories are
independent of model residency and still persist as JSON plus WAV files.

Destination names now use installed desktop entries through GIO, matching the
desktop ID or StartupWMClass and using the localized display name. Ghostty
therefore appears as Ghostty. The original window class remains available to
the input backend for paste-shortcut selection.

Validation: Make and CMake builds pass, as do the existing three desktop
integration checks. A new private-session lifecycle check covers cold startup,
queued transcription, idle and manual unloading, protection during active
work, persisted keep-loaded preferences, and failed-load history/log reporting.
The Ghostty/tmux check still inserts Unicode text and displays the friendly
name. Screenshots at 125% text scaling cover the history, preferences, and red
error states. Two real Ultra load/transcribe/idle-unload cycles produced the
same transcript, each reported 1,866 MiB of server VRAM, and each disappeared
from NVIDIA's compute-process accounting after eviction. Test artifacts are in
`scratch/desktop-redesign/`; lifecycle tests shorten the idle timeout locally.

### Desktop status and history refinements

The server state is bold and colour coded: yellow while sleeping, green when
ready, and red on failure. Loading uses a native indeterminate progress bar,
since the server does not report fractional progress. VRAM now displays model
process usage against device capacity with padded monospaced fields. A single
NVIDIA metadata query supplies capacity before the first model load; subsequent
server status updates refresh it, and unloading retains the capacity display.

The server and stats panel has a separate background from transcription history.
Visible separators divide messages, and a native trash button replaces each
recording's overflow menu. The transient notification strip is replaced by
total saved words and whole-number WPM, weighted by recording duration. Failed
transcriptions are excluded, and deleting history updates the totals. Word
counting handles Unicode and keeps apostrophe contractions together.

Validation: the desktop build, three integration checks, and private-session
lifecycle checks pass. The history check covers duration-weighted WPM,
contractions, failed results, and missing durations. Screenshots at 125% text
scaling verify sleeping, loading, and ready states, including stable VRAM and
control positions across state changes.

### Recording waveform sensitivity

Replaced the recording indicator's fixed linear gain with a logarithmic display
scale from -50 to -10 dBFS, with a noise floor and 30 ms attack / 160 ms release
smoothing. Quiet speech now produces visible bars, while louder speech retains
more variation. The recorder reports raw RMS amplitude and the UI applies the
display mapping; microphone gain, saved audio, and transcription are unchanged.

Validation: the desktop build and three integration checks pass. An isolated
overlay preview with quiet-to-loud synthetic audio shows distinct rises and
falls; the same check preserves Unicode insertion into Ghostty/tmux and keeps
the overlay mapped while stopping the recording.

### Persistent local service and desktop API client

Split the desktop's combined process manager and HTTP client into a persistent
`paraketto-service`, a private inference worker, and a desktop HTTP client. The
service binds loopback on a stable port and starts with no model allocation.
Its API remains reachable while the model sleeps, loads, unloads, or fails.
The service owns model settings, automatic eviction, a bounded transcription
queue, and manual load/unload controls. All clients share one worker. Quitting
or restarting the desktop does not terminate the service or another client's
transcription; restarting the service does not require restarting the desktop.

Recording reservations renew through the API and expire if the client crashes.
They protect long recordings before audio is submitted. Active and queued
requests also prevent unloading. Shared settings retain the existing
`preferences.ini` format. The web UI is shared with the standalone inference
server and refreshes metadata after the first lazy load. JSON/file helpers now
live outside the desktop directory, and the service links GIO/JSON-GLib without
GTK or CUDA. `make install-service` installs the service for the user's login
session; the app itself never launches or stops it.

The code review covered ownership, request serialization, cancellation,
reconnection, and API errors. Fixed stale error state during an explicit retry,
listener startup/shutdown ordering, parent-death detection for the worker, and
transport failure with queued requests. A failed preload now retains the
recording as an error without silently retrying the load. Startup has a
deadline; worker shutdown escalates if SIGTERM is ignored. API version/identity
is checked before audio is uploaded. The API is local-only, rejects other
browser origins, and has no
HTTP process-shutdown endpoint.

Validation: Make and CMake builds pass, as do the existing desktop checks and
the new service/client lifecycle suites. Coverage includes four simultaneous
requests sharing one model, queue limits, manual/idle unloading, recording
reservations, crashed clients/workers, missing weights and retry, cancellation
during loading, shutdown during inference, persisted preferences, and desktop
reconnection. Two real Ultra load/transcribe/unload cycles returned identical
text through the same service PID; each worker used 1,866 MiB and disappeared
from NVIDIA's process accounting after eviction. The service itself had no
CUDA allocation.

### Automatic local port discovery

The service now tries port 8080 and falls back to an OS-assigned free port when
occupied. Binding reserves the port directly, avoiding a check-then-bind race.
An explicit `--port` remains fixed. The desktop reads an atomically published,
owner-only endpoint file and follows port changes after service restarts;
`--service-url` remains an explicit override. Service identity and PID are
verified before audio or control requests, and clean shutdown removes the file.

Collision testing exposed cpp-httplib's default `SO_REUSEPORT`, which allowed
two listeners to share traffic. The service now uses exclusive listener binding
with `SO_REUSEADDR` for restarts. Fallback creates a fresh httplib server because
a failed bind decommissions the previous instance.

Validation: Make and CMake builds and service/desktop lifecycle checks pass.
Tests cover an occupied preferred port, fixed-port collisions (including a
listener with port sharing enabled), endpoint permissions and cleanup, crash
recovery, reconnecting the running desktop to a different port, stale PID
rejection, and the explicit URL override.

### History-first desktop layout

Implemented the selected A layout using the existing native GTK 3 controls.
Transcription history now fills the main area, with day headings, readable text,
compact time/app/duration metadata, and play/delete/copy actions. Model status,
padded monospaced VRAM, and load/unload controls sit in a compact bottom row;
word count, WPM, and Ctrl+Alt+Space sit beneath it. The header's recording control
uses microphone/stop icons, with tooltips and accessible names. Model details and the idle
countdown remain available in the status tooltip. This is a layout revision;
the GTK 4/libadwaita migration is separate.

History previews are capped at four visual lines, with a down/up chevron to
expand and collapse. Pango measures the full text so explicit paragraph breaks
also obey the limit, and truncation preserves Unicode grapheme boundaries.
Expansion stays selected through history refreshes; Copy retains the entire
transcript. Shortcut installation now refreshes the displayed binding immediately.

Validation: Make and CMake builds, four desktop integration checks, and the
desktop/service lifecycle suite pass. Preview regressions cover wrapped text,
multiple paragraphs, narrow widths, combining characters, and joined emoji.
Private-session visual checks exercise expansion and full-text copying without
touching the user's recordings or input focus.

### Stable desktop service status

The footer's status label still changed its natural width between states, moving
the adjacent VRAM field. Each state now has a static label in a homogeneous GTK
stack, which reserves the widest state at the current text scale. VRAM uses a
fixed character width and aligned decimal placeholders when readings are
unavailable; action buttons retain their own reserved space. Loading now says
“Loading…” instead of showing an indeterminate bar: the service does not expose
actual loading progress.

Validation: Make and CMake builds pass. An isolated desktop session measured
identical widget bounds and VRAM decimal positions through 12 state transitions
at both 100% and 125% text scaling, covering loading, unloading, unknown memory,
ready/busy, connection states, and load failure. Screenshots confirmed the
loading and ready states without using the GPU or changing live recordings.

### Clipboard paste for desktop dictation

A 378-byte transcript was saved correctly but disappeared when delivered to
Ghostty 1.1.3 through IBus. Ghostty logged “not enough buffer space for input
method commit”: its key-event IME path has a 128-byte staging buffer. Paraketto
had reported insertion when the commit was sent, without knowing whether the
application accepted it.

Desktop insertion now uses the normal clipboard paste path, following Speech
Note's established approach. Ordinary windows receive Ctrl+V; recognized
terminals including Ghostty receive Ctrl+Shift+V. Removed the temporary IBus
engine, asynchronous activation/restoration, and build dependency. Modifier
release waiting and the destination-window guard remain. Clipboard text stays
available for manual paste, and history now reports “Paste sent” rather than
claiming confirmed insertion. This approach tracks windows, not individual
fields or tmux panes, and does not query input-method password-purpose hints.
Wayland insertion remains unsupported.

Validation: Make and CMake desktop builds, the four desktop integration checks,
and the desktop/service lifecycle suite pass. Clipboard tests cover short text,
378-byte text, 33 KB of Unicode/multiline text, normal and terminal shortcuts,
cancellation, history-only recording, and switching windows away and back.
An additional private X11 session ran the installed Ghostty 1.1.3 with an
isolated tmux server and a raw input reader: all three payloads arrived intact
through bracketed paste (accounting for terminal newline conversion). No test
sent input to the user's desktop or loaded a GPU model.

### Durable long-form sessions and live cleanup

Paraketto now records through the service instead of accumulating a complete
recording in GTK memory. A bounded queue feeds a dedicated PCM writer, with
30-second storage blocks, roughly one-second synchronization checkpoints and
explicit captured/written/durable positions. Source discontinuities and write
failures remain visible. GTK can disappear and reconnect while recording
continues; service recovery adopts valid partial-file tails and schedules saved
speech without reopening the microphone.

SQLite holds session generations, source coverage, durable ASR/cleanup work,
immutable transcript revisions, dictionary versions, edit decisions and Stop
publications. Audio remains ordinary files. Original ASR is never overwritten:
explicit dictionary aliases and validated S1-mini replacements/deletions render
the cleaned view. Stale worker results, overlapping edits and conflicting
revision decisions are rejected. Legacy history retains its provenance and files
until explicit deletion. Database migrations use SQLite's backup API.

CPU Silero plans bounded speech groups while retaining full raw audio, including
silence. Recovery replays the unplanned boundary with detector context. Quiet
speech testing found an actual omitted word at low volume; detector-only level
normalization and conservative hysteresis address the checked cases without
altering the saved audio or ASR input. Explicit reprocessing can bypass filtering.
The pinned VAD code, model identity and independent probability fixtures are
recorded in the repository.

The service supervises Parakeet and a separate pinned llama-server for S1-mini.
The GPU gate allows both models to remain resident when they fit, but admits
only one inference job. ASR preempts cleanup and waits for actual process exit;
a failed ASR load with resident cleanup gets one retry after eviction. Worker
parent-death handling prevents orphan inference processes. Cleanup errors leave
baseline text usable, and repeated execution failures require explicit retry.
The pinned FP16 runtime needs Flash Attention disabled on the RTX 5070 Ti;
validation with it enabled exposed corrupted output.

The GTK window now has a resizable session pane above history, with Cleaned,
Original and Changes views, source progress, per-section playback, reversible
edit controls and bounded paging. Selection and scrolling suspend following
new text. The existing pill, theme and shortcut remain. Stop copies an immutable
snapshot using available cleanup plus baseline fallback, without waiting for S1.
Later cleanup updates the saved view only. Retries, restart and reprocessing
cannot replay automatic clipboard delivery. Removed destination tracking and
simulated paste from dictation, along with the old synchronous OLMoE corrector.

Validation includes isolated API/GTK lifecycle and pane interaction tests,
SQLite migration/revision tests, actual queue/write faults, VAD boundary and
recovery checks, CPU worker scheduling fixtures, and explicit GPU integration.
The first 20-run warm GPU check measured 201 ms p95 from Stop to publication;
cleanup preemption took 101 ms to actual process exit. A 125-second public-speech
comparison retained the same 212 normalized words as the existing long-file
path. A private desktop fixture observed 112.5 ms from published result to
clipboard. Exact evidence and limitations, including the real-time recording
soak, are maintained in docs/long-form-transcription-validation.md.

The 62-minute real-time capture soak completed with all 59,520,000 samples saved,
completed transcription and 3.06 MiB steady-state RSS variation. Final quiet-speech
GPU checks preserved the complete phrase at both tested low levels after both
short and 23-second pauses.

A complete live 30-second public-speech chunk subsequently measured 37.45 ms
ASR inference, 396.79 ms S1 worker time, and 485.68 ms from Stop to the saved
validated cleaned view. The Stop publication was available at 130.33 ms.
S1 steady-state generation measured roughly 370–406 tokens/s; first-request
prefill initialization and cold asset verification are reported separately.

### Removing S1 prompt-cache copy overhead

The 100-word S1 benchmark reported 551 ms wall time despite approximately 295 ms
of prefill plus decoding. Tracing the pinned server found a separate 8 GiB RAM
prompt-state cache still enabled despite `--no-cache-prompt`. Its slot-selection
path saved/restored GPU contexts before the inference timers started. With Flash
Attention disabled, value-cache copies use many small synchronized GPU transfers;
the runtime log accounted for roughly 254 ms in cache updates.

CleanupWorker and its benchmark now also pass `--cache-ram 0` and record that
setting in job configuration and runtime metadata. Three repetitions of the same
13-case sequence produced identical text, stop types and output-token counts for
all 39 paired requests. The 100-word request median fell from 556.46 to 297.78 ms;
time outside prefill/decoding fell from 259.75 to 2.89 ms. The long case remained
around one second because it had no cache-copy penalty in this sequence. A CPU
fixture now requires the disabled-cache argument to catch regressions.


### Remove S1-mini and retain durable dictation

S1-mini's output quality did not meet the personal workflow's requirements, so
removed the integration instead of substituting another cleanup model. Output is
now immutable Parakeet ASR plus explicit, reversible dictionary replacements.
The default pane is Transcript, alongside Original and dictionary Changes.
Recording, CPU Silero grouping, live progress, history/playback, retry/reprocess
and immutable copy-on-Stop publications remain.

Deleted the cleanup worker, preparation script, runtime build target, model-only
fixtures/benchmarks, diff/validation helpers and cleanup preferences/status/API.
The existing ASR scheduler already serializes inference, so the second-model GPU
gate and eviction/preemption paths are gone too. SQLite remains responsible for
session progress, audio coverage, durable ASR work, revisions and decisions;
CPU ggml remains solely for Silero.

Schema v3 backs up and migrates existing stores, archives old model-run evidence,
disables and excludes model edits from current transcripts, and preserves audio,
originals, dictionary decisions and previously copied publications. No model work
can resume after upgrade, and fresh stores contain no cleanup table. The model
edit API cannot re-enable archived changes.

Make/CMake service and desktop builds pass. Store/migration, capture, VAD,
ASR scheduling, seven legacy API groups, eleven session scenarios, four desktop
component groups and private pane/lifecycle suites pass. Removed routes return
404 and status contains only ASR. GPU benchmarks were adapted to ASR-only and
syntax/help checked; existing GPU/long-soak evidence is labelled historical in
the validation document. No user service, microphone or clipboard was touched.


## 30 October 2026 — transcription-first desktop

Replaced the vertically split transcript/history window with Transcription and
History tabs. The transcript owns the full reading area. Removed playback from
history and transcript sections, removed Original/Changes sub-tabs and per-edit
checkboxes, and made Copy the standard icon. Dictionary replacements are
highlighted inline; hovering a highlight shows its exact original wording.
Mapping uses immutable UTF-8 source offsets and rendered offsets, including
repeated aliases and length-changing replacements, with a safe plain-text
fallback for inconsistent data.

One pill controls replacements for the entire current session, including future
ASR groups and manual copy. Changes update all segments atomically; previous Stop
snapshots remain immutable. Schema v4 stores the setting per generation and
migrates mixed old dictionary decisions to all-off so existing opt-outs survive.
The old per-edit control route is replaced by the global replacements endpoint.

Pause/Resume and Stop are fixed-size icons in a reserved slot inside the
transcription pane, visible only during active capture. Pause stops acquisition,
drains and synchronizes accepted audio, and waits for the current transcription
boundary to be planned without publishing. Resume continues the same session and
sample timeline. Paused wall time is omitted. Stop, Cancel, Quit and crash recovery
all handle paused sessions. Retry after a failed pause boundary cannot bypass the
unsaved boundary. Failed Stop restores usable capture controls.

History's reprocessing action is now in its overflow menu; failed transcription
alone exposes Retry. Older-recordings navigation uses actual has_more and stays
hidden across show_all when no further page exists. The recording indicator and
keyboard shortcut remain, and opening the app restores a paused session without
restarting acquisition.

Validation covers the schema migration and atomic replacement updates, ten
capture cases, fourteen session API scenarios, replacement-range unit checks,
desktop component/lifecycle tests, and real GTK interactions at normal scale and
125% dark theme. The pane tests exercise actual Pango hover coordinates, unloaded
text pages, copy results, selection preservation and fixed control geometry
through Pause/Resume/Stop. Visual checks use screenshots in
scratch/desktop-redesign and scratch/desktop-redesign-dark-125. All checks use
private services, synthetic/public audio and Xvfb/D-Bus; the user's microphone,
clipboard and running service are untouched.

## 30 October 2026 — named model presets

The CLI and desktop service now accept `--model v2|v3|ultra`. A shared CPU-only
selector maps each name to its checkpoint filename and compatible PRKT
architecture. Ultra uses V3's architecture and vocabulary with its own weights.
The CLI keeps its V2 default and the service keeps Ultra. Preset lookup prefers
weights beside the executable, then the XDG cache; `--weights` overrides the
path. An explicit preset rejects incompatible headers before CUDA initialization.
Custom weights without a preset retain architecture auto-detection.

V2/V3 retain the standalone CLI's existing download behavior. No converted Ultra
binary is published in the download repository, so missing Ultra weights produce
the pinned preparation commands. The service never downloads during load and
keeps missing assets repairable. The service installer can persist the model and
weight flags without modifying a custom systemd unit.

API metadata distinguishes the declared model preset from its actual architecture;
Ultra now has its own display name, and arbitrary custom V3 weights never acquire
an Ultra identity from their filename. Session model revisions include the preset
alongside the existing weight/runtime fingerprints. Failed reloads clear stale
worker metadata so a previous model label cannot accompany a replacement file's
architecture and hash.

Make builds pass for both CUDA backends, service and desktop; CMake builds pass
for the CLI, service and desktop. CPU checks cover preset lookup, invalid headers,
CLI argument errors and overrides, worker argument propagation, installer quoting,
missing-weight recovery and failed-reload metadata. Existing service lifecycle
and ASR scheduling checks pass. Eight private GPU smoke runs transcribed the same
public clip: all three presets on CUTLASS and cuBLAS, plus custom V2/V3 files on
CUTLASS. Each checked `/info` identity and architecture. Evidence is in
`scratch/model-selection-smoke/results.json`; no performance claims changed.

## 31 October 2026 — learn dictionary spellings from the transcript

Selecting transcript text opens a spelling popover above the selection, with
keyboard and context-menu access. The highlight remains visible while typing.
Saving learns the original ASR alias, updates that section, and applies the new
rule to subsequent sections and new recordings. Capture continues; raw text,
previous revisions and saved Stop publications remain intact. Existing aliases
with a different destination produce an explicit conflict instead of changing
other dictionary entries silently. The Replacements switch still controls rendering.

Displayed byte offsets can differ from the ASR source after Unicode text and
length-changing replacements. The correction endpoint checks the exact selection,
section revision, generation and replacement state, maps the selection back to
the immutable source, and commits its dictionary and section revision together.
An already-running ASR job reads the updated session dictionary when committing.
The incremental `POST /dictionary/entries` API merges with the latest dictionary;
full-list saves from the desktop include an expected revision so concurrent
additions cannot be lost.

The previous replacement path reparsed the dictionary and scanned its rules for
every segment. Immutable Aho–Corasick matchers are now cached by revision, with
sparse transitions, an ASCII fast path and exact Unicode fold boundaries. The
cache retains at most four revisions with a 64 MiB target, retaining one larger
active dictionary if necessary. New revisions enter the cache only after their
database transaction commits, preventing rolled-back IDs from naming stale rules.

At 10,000 entries, dictionary processing fell from 46.17 to 0.004 ms for 100 words
and from 106.05 to 0.021 ms for 500 words on the i7-12700. Preparation costs about
33 ms per compiled revision. These are CPU dictionary-only measurements, excluding
ASR, SQLite and HTTP, with matching output hashes and edit counts for all eight
workloads. Inputs, methodology and provenance are in `docs/dictionary.md` and
`docs/dictionary-performance.json`; `make bench-dictionary` reproduces the current
path and CMake exposes the same benchmark target.

A visual check caught a flaw in the first GUI test: a popover object existed but
was not mapped. GtkLabel's Pango offsets included its parent-window allocation;
the popover expected widget-relative coordinates. Correcting that conversion
also fixed original-text hover after scrolling. The GTK regression now requires
a visibly mapped popup, checks its anchor, exercises dismissal and keyboard
reopening, and tests a stale selection without changing the dictionary. A targeted
review question records this failure mode. Exercising real dismissal also exposed
GTK continuing to use the popover after emitting `closed`; destruction now runs
on the next main-loop turn, with cancellation when the popup or app closes first.

Validation covers 750 randomized comparisons with an independent brute-force
matcher, Unicode expansions and boundaries, overlapping phrases, non-cascading
edits, cache eviction, concurrent additions, in-flight transcription and immutable
originals/publications. Store, HTTP and real GTK tests use private fixtures; the
user's running service, microphone and clipboard were not touched. Popup screenshots
and raw benchmark artifacts are in `scratch/dictionary-popover/`.

## 31 October 2026 — Dictionary tab and service-version diagnosis

Dictionary management now sits beside Transcription and History. The tab provides
Add entry, case-insensitive search over desired spellings and aliases, and
Change/Remove on each row. Editors save individual entries and keep aliases in
separate fields, preserving punctuation instead of splitting on semicolons.
Search uses pre-folded keys, waits briefly while typing, and renders at most 50
rows per page. The component lives in `dictionary_view.*`; the old menu dialog
and full-list editor were removed.

The reported “Session request failed” was an empty HTTP 404: the live service
still ran its October 27 executable, while private tests used current binaries.
Both `/dictionary` and `/sessions` were absent from that running process. The
client now explains missing Dictionary support and preserves method/path/status
for other empty HTTP errors. The shared JSON wrapper also rejects a missing root
without a GLib critical for empty or whitespace-only responses. Loading failures stay within the tab and disable
editing until retry succeeds. This exposed a deployment verification gap, now
recorded in the engineering review questions.

Individual change/remove endpoints require the dictionary revision associated
with their list index. They reject stale writes atomically, preserve unrelated
entries and reuse the existing immutable revision/matcher cache. The entry editor
keeps its contents on failure. GTK regression coverage exercises add, Unicode
and alias search, change, remove, concurrent-update conflicts, bounded pagination,
and recovery after load errors. HTTP tests exercise revision guards and alias
conflicts; a private HTTP fixture reproduces the old service's empty 404 and a
503 before recovering. Visual artifacts are in `scratch/dictionary-tab/visual/`.

Make builds and desktop component, pane, session store and session API checks pass;
the secondary CMake desktop build passes too. After confirming the live service
was sleeping with no recording leases, reloaded the desktop and service. Verified
that both processes use the rebuilt executables and the live `/dictionary` and
`/sessions` routes return HTTP 200. Deployment evidence is in
`scratch/dictionary-tab/deployment.json`.

## 31 October 2026 — click-only replacements and quieter transcripts

Replaced the draggable replacement switch with a rounded toggle button. Its
entire surface is clickable, the label says On or Off, and its size stays fixed.
The previous tests set the switch property directly and missed the interaction
problem; the GTK suite now uses real pointer clicks across the pill, drag/release
and keyboard activation, checking the persisted flag and rendered text.

Removed Saved/Transcribed/Caught up lines, spelling/dictionary-save confirmations,
copy-success text and completion overlays. Completed history entries retain text
and date/duration. Errors, interrupted recordings and warnings about incomplete
copies remain actionable; recording controls and the clock still indicate capture.
Empty notice widgets are hidden instead of leaving blank status rows. Jump to
latest appears only when away from the end, paging older sections, or actual
updates are waiting; empty polling responses no longer raise it.

The existing spelling selector trims leading/trailing Unicode whitespace before
prefilling the editor and mapping the alias. Extended the real GTK/API test to
select a phrase with accidental spaces on both sides, verify the learned alias
retains only its internal space, and check that source text/publications stay
unchanged. The suite also checks silent success and visible errors. Screenshots
and validation logs are in `scratch/replacement-toggle/`.

Make and CMake desktop builds, the real GTK pane suite and desktop lifecycle
checks pass. Reviewed the updated transcript/history screenshots, then reloaded
the idle desktop and verified it uses the rebuilt executable. The service stayed
running; deployment evidence is in `scratch/replacement-toggle/deployment.json`.

## 31 October 2026 — restore the replacement pill's appearance

The click-only change misread the requested interaction fix as permission to
replace the switch's appearance with an On/Off text button. Restored the compact
pill, white knob and separate Replacements label. Standard button input handles
clicks and Space; the knob draws only at the two endpoints, without dragging or
animation. The persisted replacement flag and transcript behavior are unchanged.

The real GTK suite passes pointer clicks across the pill, drag/release, keyboard
activation and fixed compact geometry, alongside the existing transcript,
dictionary and spelling checks. Reviewed both on/off screenshots against the
original control. Sharpened the review question to cover preserving requested
appearance as well as interaction. Rebuilt and reloaded the idle desktop, verified
its executable, and kept the service running. Artifacts are in
`scratch/replacement-pill/`.

## 1 November 2026 — commit the completed session and dictionary implementation

The session service, dictionary engine and desktop editing flow had passed their
checks and were running locally, but the implementation was still outside Git
history. New source files were untracked. There was no known failing check holding
back a commit; leaving that step unfinished was a completion error. The dictionary
needs the new session store, durable edit records and API, so those dependencies
ship with its UI, build integration, tests and the development notes above.

Before committing, reran all thirteen relevant Make test targets: storage and
dictionary matching, capture, segmentation, ASR scheduling, session API, replacement
highlights, desktop components, pane interactions, desktop lifecycle, legacy
service, model selection, service model selection and CLI model selection. They
all passed. The matcher checks include 750 comparisons against an independent
brute-force implementation; GTK checks exercise actual pointer and keyboard
input, spelling selection and Dictionary add/search/change/remove. Logs are in
`scratch/commit-dictionary/checks.log`. This run uses private CPU fixtures and
Xvfb/D-Bus; GPU performance and long-soak evidence remain the earlier documented
runs. Added a completion check and project guidance to commit validated work
before reporting it finished.

## 1 November 2026 — move the Linux app to its own branch

Master is the inference engine again: CLI, `--server`, weight tooling and benchmarks.
The GTK client only builds against X11, and it and its session service exist to serve
that one app, so both moved to the `linux-app` branch together with what only they use:
vendored SQLite, the `vendor/llama.cpp` submodule for CPU ggml, VAD fixtures, the
dictionary and long-form documents, and their tests and build targets. `linux-app`
keeps the complete tree as it stood before this change, and the native macOS app is on
`macos-app`.

Engine sources are unchanged. This change was prepared on a Mac without CUDA, so the
CUDA build itself was not run on it. Checked instead that nothing kept refers to a
removed file, that `make -n` resolves the remaining targets, and that
`make test-model-selection` passes.

## 12 November 2026 — the library throws instead of exiting

The engine is now linked into a desktop app as a library, and every failure in it
ended the process: `CUDA_CHECK` printed the error and called `exit(1)`, as did the
weight loader, the CUTLASS runners and `read_wav`. For the command line that is the
right ending. For an app it means the window disappears, and the failure that
happens in practice is an ordinary one: other jobs share the GPU and it is full.
The app worked around this by checking the weight file's size itself and by keeping
each recording on disk so that the next launch could try again.

Every such exit is now a thrown `paraketto::Error`, defined in `src/common.h`. It is
a `std::runtime_error` whose `what()` is the line that used to be printed, and it
carries the `cudaError_t` of the failed call, or `cudaSuccess` for a bad file or a
CUTLASS status. `CUDA_CHECK` and `CUBLAS_CHECK` call a small out-of-line function
that formats the message and throws. `src/paraketto_cuda.cpp` catches the error at
the top of `main`, prints `what()` and returns 1; the prefetch thread hands its
exception to the main thread, since one that leaves a thread ends the program; and
the `/transcribe` handler in `src/server.h` prints and exits as before. The
download helper and the server's bind failures still exit: only the command line
reaches them.

Throwing instead of exiting means the objects live on, so three places needed care.
`Pipeline::init` now takes the prefetched mapping before its first CUDA call and
`Weights::free` unmaps it, or a failed load would leave 1.2 GB of the weight file
mapped each time. `MelSpec::ensure_buffers` freed a buffer and then allocated its
replacement; a failed allocation left the freed pointer and the old capacity in
place, and the next shorter recording would have written to freed memory. It now
clears both first. Nothing else needed changing: every free in the destructors was
already guarded and unchecked.

A full GPU was tried with a second process that holds memory until a given amount
is free. It is `cudaErrorMemoryAllocation`, "out of memory", in every case. With
about 500 MiB free the context is created and `cudaMalloc` in `Weights::upload`
fails. With 100 MiB or less there is no room for the context, and the first CUDA
call of `Pipeline::init`, `cudaStreamCreate`, fails with the same code, also after a
`cudaDeviceReset`. With the model already loaded and 4 MiB free, `transcribe` fails
allocating its mel buffers, and the same `Pipeline` transcribes again once there is
room. After each failed load the process loaded and transcribed correctly as soon
as the other process was gone. A missing, foreign, too short, truncated or
overlong weight file throws and names the file or the two sizes.

The first version of `CUDA_CHECK` passed five arguments to the throwing function.
Transcripts were identical, but the mel stage of a 15.8-minute recording took about
2 ms longer than the old binary's 51 ms, run after run. The disassembly showed the
same instructions in the preemphasis loop, with other registers and at another
address: the larger call sites had moved the loop, not changed it. Passing only the
code, file and line, as the macro does now, moved it again and the difference went
away: 593.4 ms against 593.1 ms for the whole recording over 200 warm runs each,
mel 51.5 against 51.4, encoder and decoder equal. A timing difference of this size
in host code can be the placement of a loop and nothing else; compare the
disassembly before looking for a cause in the source.

Checked against the binary built from the previous commit, with Ultra weights:
transcripts of 240 clips (LibriSpeech, earnings22, long, difficult) and of the
15.8-minute file are byte-identical; so are the cuBLAS build's on the 100
LibriSpeech clips and the long file. `tests/bench_regression.py --expect-same`,
five sessions against five of the old binary, passes: WER unchanged on all four
sets, RTFx within 2% either way. The command line
prints the same message and exits 1 for every failure listed above, a full GPU
included; only the line number in `CUDA error at file:line` differs where a source
line moved. `make test-model-selection`, `test-model-selection-cli` and
`test-cublas-fallback` pass.

## 2026-11-13 — Retire the old Linux service and make recorder import transfer-only

The current Linux desktop is the separate `gtk-paraketto` application, which
embeds `paraketto_lib`. Its same-named predecessor on `linux-app` caused confusion
about which application was running. The recorder importer was the remaining
installed client of `paraketto-service`, using `--transcribe-only` while still
linking capture, SQLite, Silero and ggml. The requested recorder behavior is now
verified file transfer and safe eject, with no automatic transcription.

Disabled and removed the recorder transcription watcher and its dedicated
Paraketto systemd unit, override, Python transcriber, adapter and tests. Removed
their endpoint setting, obsolete runtime directories and installed worker/service
pair. Kept the transfer program, its tests and systemd unit byte-identical; the
watcher remains enabled and running. Its transfer journal and connection state
remain in place. Updated the installed instructions for transfer only. Existing
recordings and published text remain in their original locations.

Historical session audio/databases, transcription queues and migration backups,
retired configuration/scripts, and untracked recorder benchmark records are in
`~/Desktop/Recordings/archive/retired-transcription-20261113T163736Z.tar.gz`.
Verified all 459 files against SHA-256 manifests before deleting their originals.
Separate FP8 experiment artifacts, calibrated weights and abandoned source
folders are in `retired-fp8-20261113T164501Z.tar.gz` in the same archive directory;
verified its 367 files and preserved its symlink without following it. Removed
the obsolete FP8 executable, CMake build, object files and generated FP8 caches.
The current FP16 and S1 model assets remain available.

Preserved eight retired branch tips as annotated `archive/2026-11-13/*` tags:
`linux-app`, `local-file-transcription`, `s1-mini-cutlass`, `fp8`, `fp8-ultra`,
`nocuda`, `tensorrt`, and `worktree-agent-a4c791d7`. Removed the obsolete local
branch names and the clean `scratch/local-file-transcription` worktree. The three
existing remote branches (`linux-app`, `fp8`, `nocuda`) were atomically replaced
with their archive tags, with leases on the inspected tips. The other archive
tags remain local. `codex/word-timestamps` retains unique, unsuperseded work and
remains a separate branch. S1's maintained implementation is in its own repository.

Kept both FP16 backends, the library API, CLI and browser testing UI. No recorder
API or audio-conversion code from the retired branch was merged into the engine.
Updated README and agent guidance, removed obsolete ignore rules, and sharpened
the retired-dependency check. A second targeted check covers ignored generated
weights/builds and abandoned worktree folders, which branch cleanup alone misses.

Validation: all 20 isolated recorder transfer/eject tests pass; the current
desktop's six CPU/GUI suites pass on its private test display; model-selection
checks and all six CLI selector cases pass. Rebuilt both retained executables
and transcribed a public LibriSpeech clip with each. The engine's private
localhost server served the browser page, health/model metadata and a multipart
upload; its transcript matched the CLI. The temporary worker shut down cleanly.
The transfer unit is active/enabled; both transcription units are absent, with
no remaining launchers. Saved audio/text file inventory, sizes and modification
times are unchanged. These checks did not perform a physical USB transfer.

## 2026-11-13 — Remove the remaining unused dependency and small leftovers

Replaced the unused librosa development dependency with the soxr dependency
actually imported by the Common Voice sampler. Offline environment synchronization
removed 17 unneeded installed packages. Removed three unused Python imports,
the unreferenced N_FREQ constant, the stale llama.cpp/VAD acknowledgment and
the retired service reference in the preset-selection header comment.

Validation: both FP16 binaries rebuild successfully. Model-selection checks,
all six CLI selector cases and both Ultra converter tests pass. The regression
benchmark's help command and multilingual normalizer still work. The changed
Python files compile, and a 44.1-to-16 kHz soxr resampling smoke check passes
with librosa absent from the synchronized environment.

## 2026-11-13 — Accept recorder WAVs with FFmpeg-equivalent GPU resampling

The CLI and HTTP upload path now accept mono/stereo 44.1 kHz int16 and float32
WAVs directly. CUDA filtering matches the installed FFmpeg library's coefficients,
floating-point accumulation order, boundary reflection, and 16-bit rounding.
Stereo channels are resampled separately before mixing, matching FFmpeg's order;
mixing first caused one-unit PCM differences despite mathematical linearity.
The public FFmpeg API supplies coefficients through isolated impulse responses,
cached once per process, and determines the exact final output length from a
small phase-aligned suffix. All samples of normal recordings are filtered on
the GPU. Inputs shorter than 4096 frames use the CPU reference. Unsupported
filter defaults are rejected rather than silently using an approximate filter.
GPU staging stays below 50 MiB even for stereo float32, independently of total
recording length. Buffers and streams are local to each conversion and released
on success or failure.

The WAV reader maps files instead of copying their complete PCM payload, which
removes the old 512 MiB input ceiling without allocating a multi-gigabyte float
copy of stereo source audio. Disk and upload parsing now share bounds checks and
reject truncated chunks or incomplete PCM frames before conversion. Existing
16/24 kHz mono processing stays on the CPU; stereo is also accepted at those
rates. The 24 kHz resampler uses wide integer positions to avoid overflow and
float-position drift now that larger files are accepted. Pipeline::transcribe
still takes 16 kHz mono. Both Make backends and the CMake library include the new
sources and link libswresample/libavutil. The FFmpeg executable is required for
reference tests, not at inference runtime. The original 24 kHz CPU filter remains
unchanged apart from its wide indexing; it is not claimed to match FFmpeg.

Measured both matching paths on the same 9,754-second stereo int16 recording,
including output allocation, GPU transfers, synchronization and cleanup.
Three interleaved runs gave medians of 1.905 s for CPU libswresample and 0.429 s
for CUDA, a 4.4x conversion speedup. Every output sample matched in each run.
CUDA context initialization took 0.231 s separately; normal transcription has
already initialized it for the model. The full GPU output also matches the
FFmpeg command's 156,066,610 PCM samples byte-for-byte, SHA-256
58d9dbbb91a2247e7193734a117dd3fc958ab2f997a964ca2c6293a2070171f7.
The retained benchmark rejects any output mismatch. CLI audio-load timing and
HTTP audio_load_time_s expose conversion cost separately from inference.
The final full V2 CLI took 6.97 s median (6.93–7.00 s across three runs),
1,400x real time including startup, loading and conversion. Each transcript
was byte-identical to the same binary processing the FFmpeg-converted WAV.

Validation includes command-level exact comparisons for random int16/float32
mono/stereo PCM, fractional tails, the short-input threshold, clipping, silence,
impulses, tones and multiple GPU blocks. Native WAV/parser tests cover every
supported rate/format/channel combination and malformed/truncated inputs.
The engineering checklist now requires preserving the reference's stereo
mixing/resampling order. A second check catches zero-phase Nyquist test tones
that can vanish at output sample positions without any anti-alias filtering.
All 93 generated command-level equivalence cases pass, as do host ASan/UBSan
checks (protect_shadow_gap=0 for CUDA's mappings), CUDA memcheck, both Make
backends, the CMake executable, selector tests and concurrent HTTP uploads.

## 2026-11-13 — Measured CPU/CUDA audio dispatch

Audio conversion now selects CPU or CUDA by input duration, rate, channel count,
PCM format and coefficient-cache state. Native 16 kHz still bypasses resampling.
The shared FFmpeg-equivalent CUDA implementation now also handles 24 kHz using
its 50-tap, two-phase filter. The old 24 kHz FIR/interpolation implementation is
removed, so both sides of every duration cutoff produce the same FFmpeg PCM.
The 44.1 kHz path retains its 92-tap, 160-phase filter and reference mixing order.

On the i7-12700 / RTX 5070 Ti, warm CUDA cutoffs are 2.25 s for 24 kHz mono,
1.25 s for 24 kHz stereo, 1.25 s for 44.1 kHz mono, and 0.625/0.75 s for
44.1 kHz int16/float32 stereo. First-use thresholds are respectively 6, 3, 10,
and 2.5 seconds, accounting for coefficient extraction and lazy CUDA loading.
These are hardware-tuned defaults, with no runtime calibration cost. CPU calls
do not initialize GPU coefficients; the cutoff drops after the first CUDA use
of each rate. Compact, coprime impulse spacing reduces 44.1 kHz coefficient
extraction from roughly 1.9 ms to 0.3 ms without changing any coefficients.

The retained `bench-audio-dispatch` target forces CPU, CUDA and automatic paths,
checks every result against the CPU reference, and measures allocation, both
transfers, synchronization and cleanup. The 136-case warm sweep covers both
rates, formats and channel counts, with 101 interleaved repetitions near the
crossovers. Representative large allocations are warmed before the sweep:
without this, glibc's adaptive mmap threshold biased early cases by benchmark
order. First-use comparisons run each backend in a separate fresh process,
with three repetitions per candidate duration. CUDA context creation is excluded
because the transcription pipeline already initializes it. Measurements use a
performance core and were repeated after unrelated CPU compilation finished.

For one minute of mono int16 audio, the final warm measurements were 2.765 ms
CPU versus 0.977 ms CUDA at 24 kHz. At 44.1 kHz stereo, the same duration took
10.743 ms CPU versus 1.865 ms CUDA. Near a cutoff, normal clock and scheduling
variation can change the winner; the README records the measured policy and
commands for recalibrating on other hardware.

Validation: 212 command-level FFmpeg comparisons cover both input rates, random
PCM, fractional tails, clipping, tones, impulses, silence and multiple GPU
blocks. Native tests intercept actual CUDA stream creation to verify first-use
and warm dispatch, and compare samples immediately around each cutoff. Both
Make backends and the CMake embedding executable build successfully. CUDA
memcheck reports zero errors. All 156,066,610 samples of the original recording
still match the FFmpeg reference, SHA-256
58d9dbbb91a2247e7193734a117dd3fc958ab2f997a964ca2c6293a2070171f7.
The performance checklist now also checks allocator warmup bias in crossover
benchmarks.

## 2026-11-20 — Native 48 kHz OBS audio

Extended the existing FFmpeg-equivalent CPU/CUDA converter to 48 kHz mono/stereo
int16 and float32 WAVs. The GPU path reuses the 44.1 kHz polyphase kernel with a
3:1 ratio, one phase and 100 taps. Coefficients still come from the installed
libswresample's public impulse response; SIMD accumulation order, stereo mixing,
clipping, rounding and exact flush length remain shared. The WAV file and upload
parsers, CLI help and HTTP errors all advertise the new rate. Conversion remains
bounded to about 52 MiB of GPU workspace for the largest stereo float32 blocks.

Calibrated 48 kHz dispatch on the i7-12700 / RTX 5070 Ti with allocation, transfers,
synchronization and cleanup included. The 68-case warm sweep uses 101 interleaved
runs near the crossover, 31 at 5/10 seconds and 11 at 60 seconds. Warm cutoffs are
1.25 seconds for mono and 0.625/0.75 seconds for int16/float32 stereo. Separate
fresh-process measurements select 12 seconds for first-use mono and 3 seconds
for stereo, including coefficient extraction and lazy kernel loading but excluding
the CUDA context already shared with inference. CPU clips leave coefficients cold.

On the full 7,900.779-second 48 kHz stereo OBS recording, CUDA conversion took
0.343509 seconds versus 1.666602 seconds on the CPU (three interleaved runs,
performance-core affinity, warm file cache), a 4.9x speedup. Complete fresh processes
with normal CPU scheduling, including startup, reading the WAV and writing raw
PCM, took medians of 0.721057 seconds native versus 5.469586 seconds with FFmpeg,
a 7.6x speedup over three interleaved runs. The benchmark's new `--ffmpeg` option
compares every byte after each pair. All 126,412,459 samples matched; SHA-256:
7bad8e252f7a3a01ef983117bc3b21bdea27eeb7dc704a058544eba0cd1a9259.

Expanded native parser, signal, CPU/CUDA dispatch-boundary and first-use checks
to 48 kHz; 378 command-level FFmpeg comparisons cover all three resampled rates,
random int16/float32 mono/stereo, short and fractional tails, clipping, impulses,
silence, high-frequency tones and multiple GPU blocks. CUDA memcheck reports
zero errors. The separate recorder-import transcriber now passes 48 kHz int16
WAVs directly to this engine, avoiding its temporary FFmpeg conversion; its
regression test verifies the OBS file is passed unchanged without launching FFmpeg.

Both Make backends and the CMake embedding library/executable build successfully.
Native and CLI selector checks pass, as do all 35 recorder-import tests. A real
30-second OBS excerpt produces identical Ultra transcripts before and after the
FFmpeg conversion with CUTLASS, cuBLAS and the CMake executable.

## 2026-12-06 — Overlapping Ultra transcription and Nemotron diarization

The diarization branch brings the opt-in source-mapped word timestamps from
`codex/word-timestamps` onto the current engine. A native benchmark feeds the
same PCM to Ultra and the pinned Nemotron 3 Diarization SDK, then assigns
speaker labels to the word spans. It checks every word, timestamp, turn and
speaker assignment against serial inference.

On an RTX 5070 Ti, caching the predictor after blanks, replaying one CUDA Graph
per TDT step and prioritizing the ASR stream let both models finish an 87-minute
recording in 3.89 s. ASR alone took 3.17 s in the same four-trial comparison.
Both models were resident. Across the 248 diarizer windows, all 11,659 word
assignments and 1,380 turns matched. In the combined run ASR finished in
3.60 s, leaving about 0.29 s for Nemotron. The next comparison will measure
whether several GPU-side token decisions per host synchronization can reduce
joint wall time. [Benchmark and trial data](tests/diarization/README.md)

## 2026-12-06 — GPU-side TDT decoder decisions

On the diarization branch, two- and four-step CUDA Graphs advance the frame,
handle blanks and commit the two LSTM states on the GPU. Four steps dropped
CPU waits on the 87-minute meeting from 25,697 to 6,444. We tested straight
unrolling, conditional prediction after nonblank tokens, and a fused argmax,
state update and input gather. Independent repeats left joint time at about
3.89 s for all three group sizes with the fused graph. The one-step graph
stays the baseline. All decoder decisions, timestamps, 1,380 speaker turns
and 11,659 word assignments matched. The next timing target is Nemotron’s
remaining work after ASR finishes. [Measurements and reproduction](tests/diarization/multistep/README.md)

## 2026-12-06 — Overlapping Nemotron feature preparation with GPU windows

On the 87-minute meeting, the first Nemotron GPU window waited 700 ms for whole-file preprocessing. Feeding 256-second blocks started inference after 29 ms. Preparing the next block on a CPU worker while the GPU processed the current block brought joint time down from 3.902 s to 3.691 s across eight trials in two processes. Paraketto alone took 3.167 s. The median time between the transcript becoming available and the joined result fell from 289 ms to 11 ms. All timestamps, turns and word assignments matched serial inference.

The remaining gap is mostly in the period where both models run. In four late windows, Q8 matrix multiplication, its split-K reduction and input quantization accounted for 64.5% of GPU kernel time. Those operations are the next target for the native port. [Window profiles and measurements](tests/diarization/README.md#pipelining-the-nemotron-frontend)

## 2026-12-06 — Nemotron Q8 reductions under concurrent transcription

Keeping the original FP32 partial sums in registers and quantizing four inputs per lane let Nemotron finish the meeting about half a second before Paraketto. With the new kernels, allowing two Nemotron windows to start in each ASR decoding phase further reduced contention. The final four-run medians on the RTX 5070 Ti were 3.578 s for the speaker-labeled transcript and 3.158 s for Paraketto alone. Unrestricted overlap took 3.619 s with the new module and 3.705 s with the released backend. All 1,380 turns and 11,659 word assignments matched the shipped SDK, along with the transcript and timestamp JSON. [CUDA experiments and measurements](tests/diarization/q8/README.md)

## 2026-12-06 — Batching independent chunks during meeting transcription

On the 87-minute meeting, the development benchmark decoded 52 independent chunks in 614 iterations, down from 25,697. The standalone CUTLASS decoder phase fell from 950 ms to 36 ms. That setting gave the fastest Paraketto run at 2.245 s, but the speaker-labeled transcript took 3.500 s and the first chunk took 2.357 s during joint inference.

Two chunks per batch with unrestricted Nemotron window starts gave the fastest joined result tested, 3.289 s, with the first chunk ready in 0.143 s. Paraketto alone at the same width took 2.777 s. All scalar token and duration decisions, source timestamps, speaker turns and word assignments matched. The next comparison will measure the tuned Q8 and CUTLASS FP16 Nemotron projection shapes while the real ASR encoder runs. [Decision record and next experiments](docs/diarization-optimization-review.md) · [Benchmark](tests/diarization/chunks/README.md)

## 2026-12-06 — Confirming the joint decoder batch size

Two and three chunks per batch gave joined medians of 3.284 and 3.345 s on the 87-minute meeting. A fresh process with reversed starting order gave 3.326 and 3.330 s. Two chunks delivered the first callback about 46 ms earlier in both processes. All 32 trials matched the reference decisions and outputs. We will use two chunks for the joint path. [Paired measurements](tests/diarization/results/cross-chunk-narrow.csv)

## 2026-12-06 — Preparing Paraketto’s next chunk during encoding

The CPU now prepares the next chunk’s silence map and windowed frames after the current chunk finishes its upload. Both stages reuse one host frame buffer and the worker finishes before its result is consumed. In two fresh processes, two-chunk standalone ASR fell from 2.778 s to 2.597 and 2.601 s on the full meeting. Alongside the SDK diarizer, earlier ASR completion made the joined result 64–70 ms slower. Standalone ASR enables lookahead for multi-chunk recordings. The matching SDK joint control keeps serial framing. All 32 transcript, timestamp, decoder and speaker comparisons passed. [Trials](tests/diarization/results/mel-lookahead.csv)

## 2026-12-06 — GPU-resident Sortformer speaker cache

Implemented offline cache updates with stable per-speaker and global top-k selection and model-provided silence embeddings. All 24 GPU states matched the pinned SDK’s CPU algorithm element for element, including score ties, disabled rows, first compression, steady windows, tails and reset. The host can count active rows and schedule the next window without inspecting any speaker probabilities. [Differential test](tests/diarization/state/README.md)

## 2026-12-06 — Native CUDA Nemotron features

All 66,963,328 raw mel values matched the reference CPU frontend on the full meeting, including irregular streaming boundaries, and all 1,380 downstream speaker turns matched. With the native frontend feeding the SDK, warmed diarization took 1.778–1.780 s versus 3.697–3.731 s with its single-worker CPU frontend. Two compatible filterbanks can reuse a power spectrum, though the tested ASR frontend uses different arithmetic and frame centers. [Frontend implementation and timings](tests/diarization/frontend/README.md)

## 2026-12-06 — Nemotron projection precision beside a real ASR encoder

Compared the four projections across all 31 layers on captured startup and steady-state windows. All 248 tuned Q8 output hashes matched their originals. Changing just those projections to FP16 CUTLASS reduced equal-work joint time with a real Ultra encoder from 46.57 to 43.02 ms at 265 rows and from 56.01 to 52.40 ms at 530. The FP16 weights require another 87.19 MiB. Full-window accuracy and joint meeting time determine whether this change belongs in the native path. [Experiment](tests/diarization/projections/README.md) · [Measured results](tests/diarization/results/q8-fp16-encoder-load.json)

## 2026-12-06 — Production cross-chunk decoder

Promoted offline batched decoding into the library. It retains emitted symbols per row, collects full decoder traces only when requested, and grows its workspace when a later file needs more rows. The scalar path remains the library default. The production implementation passed the full paired width-two/width-three sweep, reproducing all 25,697 decisions, timestamps and speaker labels against the reference.

## 2026-12-06 — Full-recording speaker cache verification

Replayed the released SDK’s own embeddings and posteriors through the native GPU speaker cache. The input state matched at each of the 248 window boundaries in the full 87-minute meeting. [Reproduction](tests/diarization/state/README.md)

## 2026-12-06 — Native Sortformer windows with Q8 and FP16 projections

Ported the full window, from checkpoint loading to eight speaker probabilities every 10 ms. The encoder uses register-tiled attention and the reference rounding order. Production Q8 and FP16 kernels each reproduced their own outputs under concurrent Ultra inference in 13 windows. FP16 cut steady-state window time from 5.62 to 4.25 ms and the joint four-window/100-second encoder benchmark from 54.22 to 47.81 ms. Across nine public windows the two precisions returned the same 71 turns, with at most 80 ms of boundary movement. [Window parity](tests/diarization/native/README.md) · [Precision experiment](tests/diarization/projections/README.md)

## 2026-12-06 — Verify stream changes on both ASR backends

Diarizing a V2 clip exposed a cuBLAS ordering error. Its legacy batched and fallback calls used the stream chosen at initialization even when the meeting ran ASR on another stream. Rebinding the handle and workspace fixed the transcript difference. Plain and speaker-labeled runs now matched for V2, V3 and Ultra on a 30-second clip and a ten-minute excerpt on both backends. The forced-fallback test also exercises alternating streams. Refreshed the historical multistep benchmark overlay and verified its short fused run.

## 2026-12-06 — Promote tuned Q8 into the production Sortformer window

A native graph-node trace exposed separate split-K reductions that the earlier SDK experiment had already eliminated. Porting the four-value quantizer and register-local reduction cut native steady-window time from 5.66 to 4.57 ms in the paired fusion test and saved 16.56 MiB of workspace. All 365,376 tested Q8 slot probabilities stayed bit-identical to the previous native kernel. Both precisions also passed 52 complete output comparisons across fixture orders and concurrent ASR. The optimized SM120 binary executes native signed INT8 tensor-core IMMA instructions. [Fusion controls](tests/diarization/results/native-window-fusions.csv) · [Q8/FP16 comparison](tests/diarization/projections/README.md)

## 2026-12-06 — Speaker turns and timestamps in the CLI and C++ library

`transcribe_meeting` now runs Paraketto and the native Nemotron session concurrently and returns word timestamps, source spans, speaker candidates and overlapping turns. The file CLI exposes the same output through `--diarize`. FP16 is the default with two diarization windows in flight, priority for the diarizer, CPU framing lookahead and up to 52 independent ASR chunks per batch. Eight silence and tail-length cases returned empty transcripts and turns. Plain and labeled text matched for V2, V3 and Ultra on 30-second, ten-minute and 87-minute inputs on both backends. On the full meeting, the two precisions had identical ASR word spans and assigned different speaker candidates to 22 of 11,659 words. [Usage](README.md#speaker-labeled-meeting-transcripts) · [Meeting agreement](tests/diarization/results/native-meeting-agreement.json)

## 2026-12-06 — Independent speaker accuracy and word attribution

Ran the released SDK and both production CLI precisions on five public distant-microphone NOTSOFAR meetings and a separate AMI excerpt. Strict pooled diarization error on NOTSOFAR was 20.351% for the SDK, 20.331% for native Q8 and 20.322% for native FP16. Independent NIST scoring reproduced the error components. Native FP16 included the correct speaker in about 99% of candidate sets for the 4,679 uniquely time-and-spelling-matched ASR words. The subset favors clearly recognized speech. [Scoring and denominators](tests/diarization/accuracy/README.md)

## 2026-12-06 — Final native meeting schedule and end-to-end timing

Archived 364 unprofiled scheduler trials across development revisions, 18 cold-file measurements, and concurrent and isolated Nsight traces. Across eight final full-meeting trials, native FP16 delivered the structured result in 2.645 s against 2.029 s for equally batched Ultra alone. Tuned Q8 took 2.988 s joint. The original stereo WAV took 3.346 s with speakers in the normal CLI versus 3.750 s with its existing plain scalar decoder. On a ten-minute excerpt, 85.82% of FP16 diarizer GPU kernel time overlapped ASR. The latency target of complete overlap remains 0.616 s away. [Eight-step decision record](docs/diarization-optimization-review.md) · [Measured configurations and reproduction](tests/diarization/joint/README.md)

## 2026-12-06 — Reconcile CUDA toolchains in Sortformer timing

The full-window benchmark resolved CUDA to 12.9, while the production build and kernel trace used 13.1. The benchmark now links the production objects. On the identical 530-row input, unprofiled Q8 took 4.57 ms with 12.9 and 6.06 ms with 13.1. FP16 took 4.23 and 4.25 ms. A scratch 13.1 register-allocation control eliminated the compiler-reported Q8 spills, reached 4.41 ms, and returned byte-identical complete meeting JSON in 2.674 s. The shipping FP16 meeting result remains 2.645 s. [Same-run kernel and wall time, traces and reproduction](tests/diarization/joint/steady-timing.md)

## 2026-12-06 — Document offline decoder selection

Documented the 120-second single-chunk cutoff, the plain CLI and meeting defaults, and the C++ settings used for fast transcription without speaker inference. [Decoder usage](README.md#choosing-the-offline-decoder)

## 2026-12-06 — Select the file decoder automatically

The ordinary file CLI now enables the existing offline decoder batch limit of 52. A real 120-second clip used the original single-chunk path, and one additional sample selected the two-row decoder in the GPU trace. Transcripts matched the previous executable byte-for-byte on V2, V3 and Ultra on both CUTLASS and cuBLAS, including a large recording followed by a short clip in the same process. On the 87-minute stereo WAV, plain Ultra took 2.023 s inference and 2.625 s from process start to exit. [Paired CLI trials](tests/diarization/results/automatic-file-cli.csv)

## 2026-12-06 — Default to Ultra and cache the diarizer on first use

The CLI now selects Ultra by default. With `--diarize`, it looks for NVIDIA's Nemotron GGUF beside the executable and in the user cache. On the first cache miss, it downloads the pinned 102 MiB file and verifies its SHA-256 before publishing it. On the 87-minute meeting, the bare flag produced byte-identical JSON to specifying both checkpoints explicitly, including all 11,659 words and 1,385 speaker turns. The historical V2 benchmarks select V2 explicitly. [CLI usage](README.md#speaker-labeled-meeting-transcripts)

## 2026-12-06 — Readable speaker turns in the file CLI

`--diarize` now writes the speaker label once per turn. `--diarize --jsonl` keeps the full word and speaker timing data. The readable output preserved all 11,659 words from the 87-minute meeting in order, and the JSONL matched the previous CLI output byte for byte. Multi-file checks compared the two formats across V2, V3 and Ultra on CUTLASS and cuBLAS. [Output formats](README.md#speaker-labeled-meeting-transcripts)

## 2026-12-06 — Host the runtime weights together on Hugging Face

Published the converted Ultra FP16 binary and NVIDIA's original Nemotron Q8_0 GGUF alongside V2 and V3 in `localoptima/paraketto`. The CLI pins the model repo revision and verifies each download's SHA-256. A first run on a 30-second meeting excerpt downloaded Ultra and Nemotron into an empty cache. Its speaker-labeled JSONL matched both the cached rerun and the original local weights byte for byte. [Published model files](https://huggingface.co/localoptima/paraketto/tree/faf22c131d28c8eeff851322a2fd65dfdc38d864)

## 2026-12-06 — Document a clean diarization build

The previous quick start cloned the default branch, which still shipped the older CLI. The revised command selects `diarization`, fetches CUTLASS and builds the standalone executable. It also gives the first-run download size and a command that writes speaker-labeled text. [Quick start](README.md#quick-start)

## 2026-12-06 — Select a model cache with one CLI option

`--cache-dir DIR` uses that directory for transcription and diarization weights. Starting with an empty directory, plain transcription fetched Ultra and the next diarized run added only Nemotron. The full meeting transcript matched the reference byte for byte. `--weights` and `--diarize-weights` select individual files. The previous `--diarization-weights` and `--diarization-precision` spellings passed the same offline inference checks on CUTLASS and cuBLAS. [Model options](README.md#backends)

## 2026-12-06 — Remove the per-file weight flags

`--cache-dir` is now the sole CLI option for choosing where models live. The 87-minute meeting's readable transcript and JSONL each matched their saved outputs byte for byte. On two shorter clips, all three presets produced the same words with and without diarization on both CUDA backends. [Model options](README.md#backends)

## 2026-12-06 — Diarization merge review

The quick start clones the default branch with its submodules. Make now tracks the shared model layouts in the CUDA kernels, batched decoder, meeting code and both executables. Injecting a graph-instantiation failure exercised cleanup and a successful retry on the same pipeline.

Cache installs respect the downloader's umask. Killing a transfer and starting two simultaneous retries produced one verified file, both with anonymous staging and with the named-file fallback. Multi-file speaker transcripts identify each input, including empty results. The 87-minute recording reproduced its readable transcript and all 11,659 word records and 1,385 speaker intervals. [Output formats](README.md#speaker-labeled-meeting-transcripts)
