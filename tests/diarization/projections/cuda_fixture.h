#pragma once
#include "common.h"
#include <vector>

struct Event {
    cudaEvent_t e{};
    Event() { CUDA_CHECK(cudaEventCreate(&e)); }
    ~Event() { cudaEventDestroy(e); }
    void record(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(e,s)); }
    void wait() { CUDA_CHECK(cudaEventSynchronize(e)); }
    float since(const Event& begin) const {
        float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,begin.e,e)); return ms;
    }
};

struct Memory {
    std::vector<void*> owned;
    template<class T> T* allocate(size_t count) {
        T* p=nullptr; CUDA_CHECK(cudaMalloc(&p,count*sizeof(T))); owned.push_back(p); return p;
    }
    ~Memory() { for (auto p:owned) cudaFree(p); }
};
