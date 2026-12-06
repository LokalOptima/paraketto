# Link the same model, projection and ASR objects as the production engine.
WINDOW_OBJECTS = src/diarization/sortformer_window.o src/diarization/fp16_projection.o src/diarization/sortformer_gguf.o \
    src/chunk_decoder.o src/weights.o src/cutlass_gemm.o src/kernels.o src/audio_resample.o $(AUDIO_GPU)

$(WINDOW_BENCH): tests/diarization/projections/window.cpp tests/diarization/projections/encoder_load.h tests/diarization/projections/cuda_fixture.h tests/diarization/projections/window_fixture.h $(WINDOW_OBJECTS) $(CONFORMER_DEPS)
	$(CXX) $(CUDA_CXXFLAGS) $< src/conformer.cpp $(WINDOW_OBJECTS) $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@
