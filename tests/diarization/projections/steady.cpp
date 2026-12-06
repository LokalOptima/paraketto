#include "window_fixture.h"
#include <chrono>
#include <cuda_profiler_api.h>
#include <iostream>

using paraketto::diarization::SortformerProjection;
using Clock = std::chrono::steady_clock;

// Replay one production forward graph on a fixed fixture. The profiler range
// and the CUDA/host timers enclose the same launches. Validation is outside it.
static int steady_timing(const char* model_path, const char* fixture, const std::string& precision,
                         const Path& output) {
    if (precision != "q8" && precision != "fp16") throw std::runtime_error("unknown precision");
    constexpr int repeats = 12;
    Window w(fixture);
    if (w.cache_frames + w.new_rows != 530) throw std::runtime_error("expected 530-row steady fixture");
    SortformerWindow model(model_path, precision == "q8" ? SortformerProjection::q8 : SortformerProjection::cutlass_fp16);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    WindowGraph graph(model,w,stream,output.string()+".posterior");
    size_t nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph.graph,nullptr,&nodes));
    for (int i=0; i<24; ++i) CUDA_CHECK(cudaGraphLaunch(graph.executable,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    Event begin, end;
    CUDA_CHECK(cudaProfilerStart());
    const auto host_start = Clock::now();
    begin.record(stream);
    for (int i=0; i<repeats; ++i) CUDA_CHECK(cudaGraphLaunch(graph.executable,stream));
    end.record(stream);
    end.wait();
    const double wall = std::chrono::duration<double,std::milli>(Clock::now()-host_start).count();
    const double device = end.since(begin);
    CUDA_CHECK(cudaProfilerStop());
    graph.check();
    std::ofstream out;
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.open(output);
    out << "precision,rows,replays,graph_nodes,host_ms_per_window,event_ms_per_window,parity\n"
        << precision << ",530," << repeats << ',' << nodes << ',' << wall/repeats << ',' << device/repeats << ",1\n";
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}

int main(int argc, char** argv) try {
    if (argc != 5) throw std::runtime_error("Usage: steady MODEL FIXTURE q8|fp16 OUTPUT.csv");
    return steady_timing(argv[1],argv[2],argv[3],argv[4]);
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
