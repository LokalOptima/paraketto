#pragma once
#include "cuda_fixture.h"
#include "diarization/sortformer_window.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

using Path = std::filesystem::path;
using paraketto::diarization::SortformerWindow;

struct Window {
    Memory memory;
    int mel_frames, cache_frames, new_rows, output_frames;
    float *mel, *cache;
    explicit Window(const Path& path) {
        std::ifstream file(path,std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        std::array<int32_t,4> h;
        file.read(reinterpret_cast<char*>(h.data()),sizeof(h));
        mel_frames=h[0]; cache_frames=h[1]; new_rows=h[2]; output_frames=h[3];
        if (mel_frames<=0 || mel_frames>40000 || cache_frames<0 || new_rows!=(mel_frames+7)/8 ||
            cache_frames+new_rows>5000 || output_frames!=(cache_frames+new_rows)*8)
            throw std::runtime_error("invalid fixture shape");
        auto upload = [&](size_t count) -> float* {
            if (!count) return nullptr;
            std::vector<float> host(count);
            file.read(reinterpret_cast<char*>(host.data()),count*sizeof(float));
            auto* p=memory.allocate<float>(count);
            CUDA_CHECK(cudaMemcpy(p,host.data(),count*sizeof(float),cudaMemcpyHostToDevice));
            return p;
        };
        mel=upload(size_t(mel_frames)*128); cache=upload(size_t(cache_frames)*512);
        // Synchronous copies from pageable storage may stop at staging. Order
        // their device completion before a new nonblocking compute stream.
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
};

struct WindowGraph {
    Memory memory;
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    float* posterior;
    const size_t count;
    std::vector<float> reference;
    const Path dump;
    WindowGraph(SortformerWindow& model, Window& w, cudaStream_t stream, const Path& dump)
        : count(size_t(w.output_frames)*8), dump(dump) {
        auto* embeddings=memory.allocate<float>(size_t(w.new_rows)*512);
        posterior=memory.allocate<float>(count);
        auto run=[&]{model.forward(w.mel,w.mel_frames,w.cache,w.cache_frames,embeddings,posterior,stream);};
        run();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        reference=snapshot();
        std::ofstream out(dump,std::ios::binary);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out.write(reinterpret_cast<const char*>(reference.data()),count*sizeof(float));
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        run();
        CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable,graph,0));
        CUDA_CHECK(cudaGraphLaunch(executable,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check();
    }
    ~WindowGraph() { cudaGraphExecDestroy(executable); cudaGraphDestroy(graph); }
    std::vector<float> snapshot() const {
        std::vector<float> result(count);
        CUDA_CHECK(cudaMemcpy(result.data(),posterior,count*sizeof(float),cudaMemcpyDeviceToHost));
        return result;
    }
    void check() const {
        auto actual=snapshot();
        if (std::memcmp(actual.data(),reference.data(),count*sizeof(float))) {
            size_t changed=0;
            float peak=0;
            for (size_t i=0;i<count;++i) {
                changed+=actual[i]!=reference[i];
                peak=std::max(peak,std::abs(actual[i]-reference[i]));
            }
            std::ofstream failure(dump.string()+".replay",std::ios::binary);
            failure.write(reinterpret_cast<const char*>(actual.data()),count*sizeof(float));
            throw std::runtime_error(dump.string()+": changed posterior values="+std::to_string(changed)+
                                     " maximum absolute difference="+std::to_string(peak));
        }
    }
};
