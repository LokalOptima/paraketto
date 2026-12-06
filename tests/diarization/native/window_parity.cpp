#include "diarization/sortformer_window.h"
#include "common.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

using paraketto::diarization::SortformerWindow;
namespace {
struct Buffer {
    explicit Buffer(size_t count) {
        if (count) CUDA_CHECK(cudaMalloc(&data,count*sizeof(float)));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() { if (data) cudaFree(data); }
    float* data=nullptr;
};
std::vector<float> read(std::ifstream& in,size_t count) {
    std::vector<float> out(count);
    if (count) in.read(reinterpret_cast<char*>(out.data()),std::streamsize(count*sizeof(float)));
    return out;
}
void upload(float* out, const std::vector<float>& in, cudaStream_t stream) {
    if (!in.empty()) CUDA_CHECK(cudaMemcpyAsync(out, in.data(), in.size()*sizeof(float),
                                                 cudaMemcpyHostToDevice, stream));
}
struct Stats { double mean=0; float max=0; size_t flips=0; };
Stats compare(float* y,const std::vector<float>& reference) {
    std::vector<float> value(reference.size());
    CUDA_CHECK(cudaMemcpy(value.data(),y,value.size()*sizeof(float),cudaMemcpyDeviceToHost));
    Stats s{};
    for (size_t i=0;i<value.size();++i) {
        if (!std::isfinite(value[i])) throw std::runtime_error("nonfinite model output");
        const float err=std::fabs(value[i]-reference[i]);
        s.max=std::max(s.max,err); s.mean+=err;
        s.flips+=(reference[i]>0.5f)!=(value[i]>0.5f);
    }
    s.mean/=reference.size();
    return s;
}
}
int main(int argc,char** argv) try {
    if (argc<3) throw std::runtime_error("Usage: window_parity MODEL.gguf window-*.bin");
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::unique_ptr<SortformerWindow> model;
    std::cout<<"fixture,mel_frames,state_frames,emb_max,posterior_mean,posterior_max,binary_flips,activity_values,gpu_ms\n";
    bool ok=true;
    for (int file=2;file<argc;++file) {
        std::ifstream in(argv[file],std::ios::binary);
        in.exceptions(std::ios::failbit|std::ios::badbit);
        std::array<int32_t,4> h{};
        in.read(reinterpret_cast<char*>(h.data()),sizeof(h));
        const int n=h[0],s=h[1],t=h[2],native=h[3];
        if (n<1||n>40000||s<0||s>5000||t!=(n+7)/8||s+t>5000||native!=(s+t)*8)
            throw std::runtime_error("bad vendor fixture shape");
        auto mel=read(in,size_t(n)*128), state=read(in,size_t(s)*512);
        auto embs=read(in,size_t(t)*512), probabilities=read(in,size_t(native)*8);
        // Include valid float-aligned views with an unaligned float4 address.
        const int offset = file % 2;
        Buffer gpu_mel(mel.size() + offset),gpu_state(state.size()),gpu_embs(embs.size()),gpu_probs(probabilities.size());
        float* mel_view = gpu_mel.data + offset;
        upload(mel_view,mel,stream);
        upload(gpu_state.data,state,stream);
        // Construct immediately before the first nonblocking forward. Use the
        // same instance for subsequent shapes to check workspace reuse.
        if (!model) model = std::make_unique<SortformerWindow>(argv[1]);
        auto run = [&] {
            model->forward(mel_view,n,gpu_state.data,s,gpu_embs.data,gpu_probs.data,stream);
        };
        run();
        std::vector<float> first(probabilities.size()), replay(first.size());
        CUDA_CHECK(cudaMemcpyAsync(first.data(),gpu_probs.data,first.size()*sizeof(float),
                                   cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        run();
        CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable,graph,0));
        cudaEvent_t begin,end;
        CUDA_CHECK(cudaEventCreate(&begin)); CUDA_CHECK(cudaEventCreate(&end));
        CUDA_CHECK(cudaEventRecord(begin,stream));
        CUDA_CHECK(cudaGraphLaunch(executable,stream));
        CUDA_CHECK(cudaEventRecord(end,stream));
        CUDA_CHECK(cudaMemcpyAsync(replay.data(),gpu_probs.data,replay.size()*sizeof(float),
                                   cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms,begin,end));
        CUDA_CHECK(cudaEventDestroy(begin)); CUDA_CHECK(cudaEventDestroy(end));
        CUDA_CHECK(cudaGraphExecDestroy(executable)); CUDA_CHECK(cudaGraphDestroy(graph));
        if (std::memcmp(first.data(),replay.data(),first.size()*sizeof(float)))
            throw std::runtime_error("first nonblocking forward disagrees with graph replay");
        const auto e=compare(gpu_embs.data,embs),p=compare(gpu_probs.data,probabilities);
        std::cout<<argv[file]<<','<<n<<','<<s<<','<<e.max<<','<<p.mean<<','<<p.max<<','
                 <<p.flips<<','<<probabilities.size()<<','<<ms<<std::endl;
        // Across four private and nine public windows on SM120 the largest
        // full-window MAE was 7.03e-6, max error .001109, and one slot flipped.
        ok &= e.max == 0.0f && p.mean < 1e-5 && p.max < 0.0015f &&
              p.flips <= std::max<size_t>(1,probabilities.size()/16000);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return ok?0:1;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 2;}
