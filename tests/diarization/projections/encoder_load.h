#pragma once
#include "paraketto.h"
#include "cuda_fixture.h"
#include <cstring>
#include <vector>

struct Asr {
    paraketto::Pipeline pipe;
    cudaStream_t regular{},priority{};
    int frames=0, encoded=0;
    std::vector<half> reference;
    Asr(const char* audio, const char* weights) {
        pipe.init(paraketto::Weights::prefetch(weights)); regular=pipe.stream;
        int least,highest; CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least,&highest));
        CUDA_CHECK(cudaStreamCreateWithPriority(&priority,cudaStreamNonBlocking,highest));
        pipe.cuda_model.stream=priority;
        auto wav=paraketto::read_wav(audio);
        if (wav.samples.size()<1600000) throw std::runtime_error("need 100 seconds for the encoder load");
        int total=0; pipe.mel.compute(wav.samples.data(),1600000,pipe.cuda_model.mel_fp32,total,frames,priority);
        encoded=pipe.cuda_model.encode_gpu(frames);
        CUDA_CHECK(cudaStreamSynchronize(priority));
        reference=snapshot();
    }
    ~Asr() { pipe.cuda_model.stream=regular; cudaStreamDestroy(priority); }
    std::vector<half> snapshot() {
        std::vector<half> out(size_t(encoded)*paraketto::D_JOINT);
        CUDA_CHECK(cudaMemcpy(out.data(),pipe.cuda_model.enc_proj_all,out.size()*sizeof(half),cudaMemcpyDeviceToHost));
        return out;
    }
    void check() {
        auto actual=snapshot();
        if (std::memcmp(actual.data(),reference.data(),actual.size()*sizeof(half)))
            throw std::runtime_error("concurrent ASR encoder output changed");
    }
};
