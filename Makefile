# CUDA toolkit: newest /usr/local/cuda-* install, else nvcc from PATH.
# Override with CUDA_HOME=/path/to/cuda.
CUDA_LATEST  := $(lastword $(sort $(wildcard /usr/local/cuda-*)))
NVCC_IN_PATH := $(shell command -v nvcc 2>/dev/null)
CUDA_HOME    ?= $(or $(CUDA_LATEST),$(patsubst %/bin/nvcc,%,$(NVCC_IN_PATH)),/usr/local/cuda)

# GPU arch: auto-detected from the installed GPU (e.g. 12.0 -> sm_120).
# Override with ARCH=sm_XX.
GPU_CC   := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
ARCH     ?= $(if $(GPU_CC),sm_$(GPU_CC),sm_120)

CXX      = g++
NVCC     = $(CUDA_HOME)/bin/nvcc
NVFLAGS  = -std=c++17 -O3 -I$(CUDA_HOME)/include -Isrc --expt-relaxed-constexpr

HF_BASE     = https://huggingface.co/localoptima/paraketto/resolve/main
WEIGHTS_DIR = $(or $(XDG_CACHE_HOME),$(HOME)/.cache)/paraketto
WEIGHTS     = $(WEIGHTS_DIR)/paraketto-fp16.bin

.DEFAULT_GOAL := paraketto.cuda

.PHONY: bench-all bench-cuda bench-cublas bench-v3 weights weights-export download-data download-data-v3 download-weights check-weights repack clean

# Verify paraketto-fp16.bin is the expected format (PRKT v2)
check-weights: $(WEIGHTS)
	@v=$$(od -An -td4 -N4 -j4 $(WEIGHTS) | tr -d ' '); \
	if [ "$$v" != "2" ]; then \
		echo "ERROR: paraketto-fp16.bin is version $$v, expected 2. Run: uv run python scripts/repack_weights.py"; \
		exit 1; \
	fi

# Download benchmark data from HuggingFace
data/librispeech/manifest.json:
	@echo "Downloading benchmark data..."
	@wget -q --show-progress -O bench-data.tar.gz $(HF_BASE)/bench-data.tar.gz && \
		tar xzf bench-data.tar.gz && \
		rm bench-data.tar.gz && \
		echo "Downloaded $$(find data/ -name '*.wav' | wc -l) wav files"

data/german/manifest.json:
	@echo "Downloading V3 benchmark data..."
	@wget -q --show-progress -O bench-data-v3.tar.gz $(HF_BASE)/bench-data-v3.tar.gz && \
		tar xzf bench-data-v3.tar.gz && \
		rm bench-data-v3.tar.gz && \
		echo "Downloaded $$(find data/german data/italian data/french -name '*.wav' | wc -l) wav files"

download-data: data/librispeech/manifest.json
download-data-v3: data/german/manifest.json

# Download weights from HuggingFace
$(WEIGHTS):
	@mkdir -p $(WEIGHTS_DIR)
	@echo "Downloading paraketto-fp16.bin..."
	@wget -q --show-progress -O $@ $(HF_BASE)/paraketto-fp16.bin
	@echo "Downloaded $@ ($$(du -h $@ | cut -f1))"

download-weights: $(WEIGHTS)
weights: $(WEIGHTS)

BENCH_SEP = @printf '\n%s\n%s\n%s\n' '━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━' '  $(1)'

bench-all: paraketto.cuda paraketto.cublas data/librispeech/manifest.json $(WEIGHTS) check-weights
	$(call BENCH_SEP,C++ CUDA · paraketto_cuda.cpp + CUTLASS FP16)
	@uv run python tests/bench_native.py paraketto.cuda
	$(call BENCH_SEP,C++ cuBLAS · paraketto_cuda.cpp + cuBLAS FP16)
	@uv run python tests/bench_native.py paraketto.cublas

bench-cuda: paraketto.cuda data/librispeech/manifest.json $(WEIGHTS) check-weights
	uv run python tests/bench_native.py paraketto.cuda

bench-cublas: paraketto.cublas data/librispeech/manifest.json $(WEIGHTS) check-weights
	uv run python tests/bench_native.py paraketto.cublas

bench-v3: paraketto.cuda data/german/manifest.json
	uv run python tests/test_v3_multilingual.py paraketto.cuda

# Re-generate weights from ONNX (only needed if export script changes)
weights-export: scripts/export_weights.py
	uv run python scripts/export_weights.py

# C++ / CUDA build
CHUNK_HEADERS = src/chunk_decoder.h src/conformer.h src/model_defs.h src/timestamps.h

src/kernels.o: src/kernels.cu src/kernels.h src/chunk_kernels.cuh $(CHUNK_HEADERS) src/common.h
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) -c $< -o $@

src/chunk_decoder.o: src/chunk_decoder.cpp $(CHUNK_HEADERS) src/common.h src/kernels.h src/gemm.h src/vocab.h src/vocab_v3.h
	$(CXX) $(CUDA_CXXFLAGS) -c $< -o $@

SHARED_HEADERS = $(CHUNK_HEADERS) src/paraketto.h src/download.h src/diarization.h src/model_selection.h src/common.h src/wav.h src/audio_resample.h src/mel.h src/vocab.h src/vocab_v3.h src/server.h src/web_ui.h src/gpu_status.h

# Shared CUDA backend flags
CUDA_CXXFLAGS = -std=c++17 -O3 -march=native -flto=auto -Wno-deprecated-declarations -I$(CUDA_HOME)/include -Ithird_party -Isrc
CUDA_LDFLAGS  = -flto=auto -L$(CUDA_HOME)/lib64 -lcudart -lpthread -ldl
AUDIO_CFLAGS = $(shell pkg-config --cflags libswresample libavutil)
AUDIO_LIBS = $(shell pkg-config --libs libswresample libavutil)
AUDIO_GPU = src/audio_resample_cuda.o
CUTLASS_INC   = -Ithird_party/cutlass/include -Ithird_party/cutlass/tools/util/include

# Friendly error when the CUTLASS submodule hasn't been initialized
third_party/cutlass/include:
	@echo "ERROR: CUTLASS submodule missing. Run: git submodule update --init third_party/cutlass"; exit 1
src/weights.o: src/weights.cpp src/model_defs.h src/common.h
	$(CXX) $(CUDA_CXXFLAGS) -I$(CUDA_HOME)/include -c $< -o $@

src/audio_resample.o: src/audio_resample.cpp src/audio_resample.h src/common.h
	pkg-config --exists libswresample libavutil
	$(CXX) $(CUDA_CXXFLAGS) $(AUDIO_CFLAGS) -c $< -o $@

src/audio_resample_cuda.o: src/audio_resample_cuda.cu src/audio_resample.h src/common.h
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) -c $< -o $@



CONFORMER_DEPS = src/paraketto_cuda.cpp src/conformer.cpp src/kernels.h src/gemm.h $(SHARED_HEADERS)

DIAR_NATIVE = src/diarization/frontend.o src/diarization/sortformer_gguf.o \
    src/diarization/sortformer_window.o src/diarization/fp16_projection.o src/diarization/speaker_cache.o \
    src/diarization/session.o src/diarization/attribution.o src/diarization/meeting.o

src/diarization/%.o: src/diarization/%.cu src/common.h
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) $(CUTLASS_INC) -c $< -o $@

src/diarization/%.o: src/diarization/%.cpp src/common.h
	$(CXX) $(CUDA_CXXFLAGS) -c $< -o $@

src/diarization/frontend.o: src/diarization/frontend.h src/diarization/frontend_log.cuh
src/diarization/sortformer_gguf.o: src/diarization/sortformer_gguf.h
src/diarization/fp16_projection.o: src/diarization/fp16_projection.h src/cutlass_nt.cuh | third_party/cutlass/include
src/diarization/sortformer_window.o: src/diarization/sortformer_window.h src/diarization/sortformer_gguf.h src/diarization/q8_tensorcore.cuh src/diarization/sortformer_attention.cuh src/diarization/fp16_projection.h src/diarization/speaker_cache.h
src/diarization/speaker_cache.o: src/diarization/speaker_cache.h
src/diarization/session.o: src/diarization.h src/timestamps.h src/diarization/frontend.h src/diarization/sortformer_window.h src/diarization/speaker_cache.h
src/diarization/attribution.o: src/diarization.h src/timestamps.h
src/diarization/meeting.o: $(SHARED_HEADERS)

# CUTLASS GEMM backend (default — no cuBLAS dependency, cudart only)
src/cutlass_gemm.o: src/cutlass_gemm.cu src/cutlass_nt.cuh src/gemm.h src/kernels.h src/common.h | third_party/cutlass/include
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) $(CUTLASS_INC) -c $< -o $@

paraketto.cuda: $(DIAR_NATIVE) $(CONFORMER_DEPS) src/chunk_decoder.o src/weights.o src/kernels.o src/cutlass_gemm.o src/audio_resample.o $(AUDIO_GPU)
	$(CXX) $(CUDA_CXXFLAGS) $(AUDIO_CFLAGS) -DBACKEND_NAME='"CUTLASS FP16"' src/paraketto_cuda.cpp src/conformer.cpp $(DIAR_NATIVE) src/chunk_decoder.o src/weights.o src/kernels.o src/cutlass_gemm.o src/audio_resample.o $(AUDIO_GPU) $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@

# cuBLAS GEMM backend (faster on some shapes, requires libcublas)
src/cublas_gemm.o: src/cublas_gemm.cu src/gemm.h src/kernels.h src/common.h
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) -c $< -o $@

paraketto.cublas: $(DIAR_NATIVE) $(CONFORMER_DEPS) src/chunk_decoder.o src/weights.o src/kernels.o src/cublas_gemm.o src/audio_resample.o $(AUDIO_GPU)
	$(CXX) $(CUDA_CXXFLAGS) $(AUDIO_CFLAGS) -DBACKEND_NAME='"cuBLAS FP16"' src/paraketto_cuda.cpp src/conformer.cpp $(DIAR_NATIVE) src/chunk_decoder.o src/weights.o src/kernels.o src/cublas_gemm.o src/audio_resample.o $(AUDIO_GPU) $(CUDA_LDFLAGS) $(AUDIO_LIBS) -lcublas -lcublasLt -o $@

# Convert existing weight files to current format (run once after updating)
repack: $(WEIGHTS)
	uv run python scripts/repack_weights.py $(WEIGHTS)

bench_gemm: tests/bench_gemm.cu
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) $(CUTLASS_INC) tests/bench_gemm.cu -lcublas -lcublasLt -o $@

bench_splitk: tests/bench_splitk.cu
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) $(CUTLASS_INC) tests/bench_splitk.cu -lcublas -lcublasLt -o $@

bench_tiles: tests/bench_tiles.cu
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) $(CUTLASS_INC) tests/bench_tiles.cu -lcublas -lcublasLt -o $@

bench_ff2: tests/bench_ff2.cu
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) $(CUTLASS_INC) tests/bench_ff2.cu -lcublas -lcublasLt -o $@

.PHONY: test-cublas-fallback
test-cublas-fallback: scratch/test_cublas_fallback
	./scratch/test_cublas_fallback

scratch/test_cublas_fallback: tests/test_cublas_fallback.cpp src/cublas_gemm.o src/kernels.o src/gemm.h src/common.h
	mkdir -p scratch
	$(CXX) $(CUDA_CXXFLAGS) $< src/cublas_gemm.o src/kernels.o $(CUDA_LDFLAGS) -lcublas -lcublasLt -Wl,--wrap=cublasLtMatmulAlgoGetHeuristic -o $@

clean:
	rm -f paraketto.cuda paraketto.cublas
	rm -f bench_ff2 bench_gemm bench_splitk bench_tiles
	rm -f src/*.o src/diarization/*.o
	rm -f scratch/test_cublas_fallback scratch/test_model_selection
	rm -f scratch/test_audio_resample scratch/dump_audio scratch/bench_audio_resample scratch/bench_audio_dispatch

.PHONY: test-model-selection test-model-selection-cli
test-model-selection: scratch/test_model_selection
	./scratch/test_model_selection

scratch/test_model_selection: tests/test_model_selection.cpp src/model_selection.h
	mkdir -p scratch
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -Isrc $< -o $@

test-model-selection-cli: paraketto.cuda
	uv run --no-project python tests/test_model_selection_cli.py

.PHONY: test-audio-resample
test-audio-resample: scratch/test_audio_resample scratch/dump_audio
	./scratch/test_audio_resample
	python3 tests/test_audio_ffmpeg.py

scratch/test_audio_resample: tests/test_audio_resample.cpp src/wav.h src/audio_resample.h src/common.h src/audio_resample.o $(AUDIO_GPU)
	mkdir -p scratch
	$(CXX) $(CUDA_CXXFLAGS) $< src/audio_resample.o $(AUDIO_GPU) $(CUDA_LDFLAGS) $(AUDIO_LIBS) -Wl,--wrap=cudaStreamCreateWithFlags -o $@

scratch/dump_audio: tests/dump_audio.cpp src/wav.h src/audio_resample.h src/common.h src/audio_resample.o $(AUDIO_GPU)
	mkdir -p scratch
	$(CXX) $(CUDA_CXXFLAGS) $< src/audio_resample.o $(AUDIO_GPU) $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@

scratch/bench_audio_resample: tests/bench_audio_resample.cpp src/audio_resample.h src/common.h src/audio_resample.o $(AUDIO_GPU)
	mkdir -p scratch
	$(CXX) $(CUDA_CXXFLAGS) $(AUDIO_CFLAGS) $< src/audio_resample.o $(AUDIO_GPU) $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@

.PHONY: bench-audio-dispatch
bench-audio-dispatch: scratch/bench_audio_dispatch
	nvidia-smi
	./scratch/bench_audio_dispatch

scratch/bench_audio_dispatch: tests/bench_audio_dispatch.cpp src/audio_resample.h src/common.h src/audio_resample.o $(AUDIO_GPU)
	mkdir -p scratch
	$(CXX) $(CUDA_CXXFLAGS) $(AUDIO_CFLAGS) $< src/audio_resample.o $(AUDIO_GPU) $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@

.PHONY: test-timestamps
test-timestamps: scratch/test_timestamps
	./scratch/test_timestamps

scratch/test_timestamps: tests/test_timestamps.cpp src/timestamps.h
	@mkdir -p $(@D)
	$(CXX) -std=c++17 -O2 -Isrc $< -o $@

# Optional development benchmark. The regular builds have no NeMo SDK dependency.
DIAR_TEST = tests/diarization
DIAR_BUILD = scratch/diarization

$(DIAR_BUILD)/hooks.so: $(DIAR_TEST)/phase_gate.cpp $(DIAR_TEST)/phase_gate.h $(DIAR_TEST)/frontend.cpp $(DIAR_TEST)/frontend.h
	@mkdir -p $(@D)
	$(CXX) -std=c++17 -O3 -shared -fPIC -pthread -I$(CUDA_HOME)/include $(filter %.cpp,$^) -L$(CUDA_HOME)/lib64 -lcudart -ldl -o $@

$(DIAR_BUILD)/bench: $(DIAR_TEST)/bench.cpp $(DIAR_TEST)/q8/fingerprint.h $(DIAR_BUILD)/hooks.so $(CONFORMER_DEPS) src/chunk_decoder.o src/weights.o src/kernels.o src/cutlass_gemm.o src/audio_resample.o $(AUDIO_GPU)
	@test -f "$(NEMO_SDK)/include/nemo_speech/diar.h" || { echo "Use tests/diarization/run.sh with the v0.3.1 CUDA SDK"; exit 1; }
	$(CXX) $(CUDA_CXXFLAGS) -I"$(NEMO_SDK)/include" $< src/conformer.cpp $(filter %.o,$^) \
	    -L$(@D) -l:hooks.so -L"$(NEMO_SDK)/lib" -lnemo_speech_asr_c -Wl,-rpath-link,"$(NEMO_SDK)/lib" \
	    -Wl,-rpath,'$$ORIGIN' $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@

$(DIAR_BUILD)/native-joint: $(DIAR_TEST)/joint/bench.cpp $(DIAR_NATIVE) $(CONFORMER_DEPS) src/chunk_decoder.o src/kernels.o src/cutlass_gemm.o src/weights.o src/audio_resample.o $(AUDIO_GPU)
	@mkdir -p $(@D)
	$(CXX) $(CUDA_CXXFLAGS) $< src/conformer.cpp $(filter %.o,$^) $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@

.PHONY: test-diarization-attribution
test-diarization-attribution: scratch/test_diarization_attribution
	./scratch/test_diarization_attribution

scratch/test_diarization_attribution: tests/test_diarization_attribution.cpp src/diarization/attribution.cpp src/diarization.h src/timestamps.h src/common.h
	@mkdir -p $(@D)
	$(CXX) -std=c++17 -O2 -Isrc -I$(CUDA_HOME)/include $(filter %.cpp,$^) -o $@
