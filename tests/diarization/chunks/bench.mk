CHUNK_TEST = tests/diarization/chunks
CHUNK_BUILD = scratch/diarization/chunks/build
CHUNK_FILES = tests/diarization/bench.cpp
CHUNK_SDK_LIB = $(NEMO_SDK)/lib

$(CHUNK_BUILD)/.stage: $(CHUNK_FILES) $(CHUNK_TEST)/instrument.patch
	@mkdir -p $(CHUNK_BUILD)
	cp --parents $(CHUNK_FILES) $(CHUNK_BUILD)
	cd $(CHUNK_BUILD) && patch --batch --fuzz=0 -p1 < $(abspath $(CHUNK_TEST)/instrument.patch)
	touch $@

$(CHUNK_BUILD)/bench: $(CHUNK_BUILD)/.stage $(CHUNK_TEST)/decoder_gemms.h $(DIAR_TEST)/q8/fingerprint.h $(DIAR_BUILD)/hooks.so $(CONFORMER_DEPS) src/chunk_decoder.o src/kernels.o src/cutlass_gemm.o src/weights.o src/audio_resample.o $(AUDIO_GPU)
	$(CXX) -I$(CHUNK_TEST) -I$(DIAR_TEST) $(CUDA_CXXFLAGS) -I"$(NEMO_SDK)/include" \
	    $(CHUNK_BUILD)/tests/diarization/bench.cpp src/conformer.cpp $(filter %.o,$^) \
	    -L$(DIAR_BUILD) -l:hooks.so -L"$(CHUNK_SDK_LIB)" -lnemo_speech_asr_c -Wl,-rpath-link,"$(CHUNK_SDK_LIB)" \
	    $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@
