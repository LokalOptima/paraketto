#include "encoder_load.h"
#include "window_fixture.h"
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>

using namespace paraketto::diarization;
using Clock = std::chrono::steady_clock;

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
