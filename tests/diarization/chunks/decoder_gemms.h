#pragma once
#include "conformer.h"
#include "gemm.h"
#include <array>
#include <fstream>
namespace paraketto {
inline void measure_decoder_gemms(CudaModel& m, const std::string& path) {
    struct Buffer {
        half* data = nullptr;
        ~Buffer() { if (data) cudaFree(data); }
    } buffer;
    CUDA_CHECK(cudaMalloc(&buffer.data,52 * size_t(std::max(4*D_PRED,m.w->config.d_output))*sizeof(half)));
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << "round,shape,rows,us\n";
    auto stream = m.stream;
    struct Events {
        cudaEvent_t begin{}, end{};
        ~Events() { if (begin) cudaEventDestroy(begin); if (end) cudaEventDestroy(end); }
    } events;
    CUDA_CHECK(cudaEventCreate(&events.begin));
    CUDA_CHECK(cudaEventCreate(&events.end));
    const std::array<int,5> widths{1,4,8,16,52};
    for (int pass = 0; pass < 4; ++pass) {
        for (size_t j=0; j<widths.size(); ++j) {
            int rows=widths[pass%2 ? widths.size()-j-1 : j];
            for (std::string shape : {"lstm","dec_proj","out_proj"}) {
                auto launch = [&] {
                    if (shape=="lstm")
                        gemm_nt(stream,m.w->embed_w,rows,2*D_PRED,m.lstm_combined_w[0],4*D_PRED,buffer.data);
                    else if (shape=="dec_proj")
                        gemm_nn(stream,m.w->embed_w,rows,D_PRED,m.w->dec_proj_w,D_JOINT,buffer.data);
                    else
                        gemm_nn(stream,m.w->embed_w,rows,D_JOINT,m.w->out_proj_w,m.w->config.d_output,buffer.data);
                };
                struct Graph {
                    cudaGraph_t graph{};
                    cudaGraphExec_t exec{};
                    ~Graph() { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
                } g;
                CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                try {
                    for (int i=0; i<64; ++i) launch();
                } catch (...) {
                    cudaStreamEndCapture(stream,&g.graph);
                    throw;
                }
                CUDA_CHECK(cudaStreamEndCapture(stream,&g.graph));
                CUDA_CHECK(cudaGraphInstantiate(&g.exec,g.graph,0));
                CUDA_CHECK(cudaGraphLaunch(g.exec,stream));
                CUDA_CHECK(cudaEventRecord(events.begin,stream));
                for (int r=0; r<8; ++r) CUDA_CHECK(cudaGraphLaunch(g.exec,stream));
                CUDA_CHECK(cudaEventRecord(events.end,stream));
                CUDA_CHECK(cudaEventSynchronize(events.end));
                float ms=0;
                CUDA_CHECK(cudaEventElapsedTime(&ms,events.begin,events.end));
                out << pass << ',' << shape << ',' << rows << ',' << ms*1000/(64*8) << '\n';
            }
        }
    }
}
}
