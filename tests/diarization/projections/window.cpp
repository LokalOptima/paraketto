#include "encoder_load.h"
#include "diarization/sortformer_window.h"
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>

using namespace paraketto::diarization;
using Path = std::filesystem::path;
using Clock = std::chrono::steady_clock;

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

// Four windows and one encoder call give both workloads time to overlap while
// keeping identical work across methods. All validation copies are outside the timing.
static void trial(const WindowGraph* g, cudaStream_t stream, Asr& asr, bool encode, std::ostream& out) {
    constexpr int repeats=4;
    Event anchor, p0, p1, a0, a1;
    anchor.record(stream); anchor.wait();
    std::promise<void> start, ready;
    auto trigger=start.get_future();
    auto worker=std::async(std::launch::async,[&]{
        ready.set_value(); trigger.wait();
        if (g) {
            p0.record(stream);
            for (int i=0;i<repeats;++i) CUDA_CHECK(cudaGraphLaunch(g->executable,stream));
            p1.record(stream); p1.wait();
        }
    });
    ready.get_future().wait();
    auto begin=Clock::now(); start.set_value();
    if (encode) {
        a0.record(asr.priority);
        asr.pipe.cuda_model.encode_gpu(asr.frames);
        a1.record(asr.priority); a1.wait();
    }
    worker.get();
    const auto wall=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    const auto a=encode?a0.since(anchor):0, b=encode?a1.since(anchor):0;
    const auto c=g?p0.since(anchor):0, d=g?p1.since(anchor):0;
    const auto overlap=std::max(0.0f,std::min(b,d)-std::max(a,c));
    out<<(g?repeats:0)<<','<<wall<<','<<b-a<<','<<(d-c)/repeats<<','<<overlap<<'\n';
    if (encode) asr.check();
    if (g) g->check();
}

int main(int argc,char** argv) try {
    if (argc<7) throw std::runtime_error("Usage: window GGUF ASR_WEIGHTS WAV PREFIX forward|reverse FIXTURE...");
    const std::string order=argv[5];
    const bool reverse=order=="reverse";
    if (!reverse && order!="forward") throw std::runtime_error("unknown order");
    Asr asr(argv[3],argv[2]);
    cudaStream_t stream; CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    SortformerWindow q8(argv[1]), fp16(argv[1],SortformerProjection::cutlass_fp16);
    std::ofstream out(std::string(argv[4])+"."+order+".csv");
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<"window,mode,projection,rep,replays,wall_ms,encoder_ms,per_window_ms,overlap_ms\n";
    for (int i=6;i<argc;++i) {
        const Path path=argv[reverse?argc-1-(i-6):i];
        auto name=path.stem().string();
        Window fixture(path);
        std::array<std::unique_ptr<WindowGraph>,2> graphs;
        constexpr const char* names[]={"q8","fp16"};
        for (int j=0;j<2;++j) {
            int m=(j+int(reverse))%2;
            const std::string dump=std::string(argv[4])+"."+order+"."+name+"."+names[m]+".f32";
            graphs[m]=std::make_unique<WindowGraph>(m?fp16:q8,fixture,stream,dump);
        }
        for (int rep=0;rep<4;++rep) {
            out<<name<<",encoder,none,"<<rep<<',';
            trial(nullptr,stream,asr,true,out);
            for (int j=0;j<2;++j) {
                int m=(rep+j+int(reverse))%2;
                for (int k=0;k<2;++k) {
                    bool shared=(k+rep+int(reverse))%2;
                    out<<name<<','<<(shared?"shared":"solo")<<','<<names[m]<<','<<rep<<',';
                    trial(graphs[m].get(),stream,asr,shared,out);
                }
            }
        }
        out.flush();
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
