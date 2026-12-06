# Included after the engine Makefile so CUDA_HOME, ARCH and compiler flags match.
STEP_TEST := tests/diarization/multistep
SDK_LIB := $(NEMO_SDK)/lib
$(STEP_BUILD)/kernels.o: $(STEP_BUILD)/src/kernels.cu
	$(NVCC) $(NVFLAGS) -arch=$(ARCH) -rdc=true -I$(STEP_TEST) -c $< -o $@

$(STEP_BUILD)/device-link.o: $(STEP_BUILD)/kernels.o
	$(NVCC) -arch=$(ARCH) -dlink $< -lcudadevrt -o $@

$(STEP_BUILD)/bench: $(STEP_BUILD)/tests/diarization/bench.cpp $(STEP_BUILD)/src/conformer.cpp \
    $(STEP_TEST)/batch_decoder.cpp $(STEP_BUILD)/kernels.o $(STEP_BUILD)/device-link.o \
    $(DIAR_BUILD)/hooks.so src/weights.o src/cutlass_gemm.o src/audio_resample.o $(AUDIO_GPU)
	$(CXX) -I$(STEP_BUILD)/src -I$(STEP_TEST) -Itests/diarization $(CUDA_CXXFLAGS) \
	    -I"$(NEMO_SDK)/include" $(filter %.cpp %.o,$^) \
	    -L$(DIAR_BUILD) -l:hooks.so -L"$(SDK_LIB)" -lnemo_speech_asr_c -Wl,-rpath-link,"$(SDK_LIB)" \
	    $(CUDA_LDFLAGS) $(AUDIO_LIBS) -o $@
