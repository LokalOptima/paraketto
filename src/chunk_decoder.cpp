#include "chunk_decoder.h"
#include "common.h"
#include "gemm.h"
#include "kernels.h"
#include "vocab.h"
#include <algorithm>

namespace paraketto {
void prepare_rows(const RowCommand*, const CudaModel&, const half*, RecurrentBuffers,
                  half*, half*, int, bool);
void chunk_lstm(const half*, const half*, half*, half*, int, cudaStream_t);
void chunk_concat(const half*, const half*, half*, int, cudaStream_t);
void chunk_argmax(const half*, int2*, int, const ModelConfig&, cudaStream_t);

ChunkDecoder::~ChunkDecoder() { release(); }
void ChunkDecoder::release() {
    for (auto& width : graphs) {
        for (auto& exec : width) {
            if (exec) cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
    }
    if (device_result) cudaFree(device_result);
    if (host_result) cudaFreeHost(host_result);
    if (commands) cudaFreeHost(commands);
    if (arena) cudaFree(arena);
    arena = nullptr;
    commands = device_commands = nullptr;
    host_result = device_result = nullptr;
    capacity = 0;
}
void ChunkDecoder::reset() {
    trace.clear();
    inputs.clear();
    iterations = 0;
    collecting = false;
}
void ChunkDecoder::record(int chunk, int frame, int token, int duration, int advance) {
    if (trace.size() <= static_cast<size_t>(chunk)) trace.resize(chunk+1);
    trace[chunk].push_back({frame,token,duration,advance});
}
void ChunkDecoder::reserve(const CudaModel& m, int rows) {
    if (rows < 1 || rows > int(graphs.size())) throw Error("decoder batch width must be 1 through 64");
    if (rows <= capacity) return;
    release();
    // All captured device pointers stay stable across groups and batch widths.
    size_t per = size_t(m.T_max) * D_JOINT + 3 * D_JOINT + 14 * D_PRED + m.w->config.d_output;
    CUDA_CHECK(cudaMalloc(&arena, rows * per * sizeof(half)));
    half* cursor = arena;
    auto take = [&](size_t per_row) {
        auto* start = cursor;
        cursor += rows * per_row;
        return start;
    };
    encoder = take(size_t(m.T_max) * D_JOINT);
    for (auto* pair : {states.h, states.c, states.next_h, states.next_c})
        for (int layer = 0; layer < 2; ++layer) pair[layer] = take(D_PRED);
    frame_rows = take(D_JOINT);
    concat = take(2 * D_PRED);
    gates = take(4 * D_PRED);
    projection = take(D_JOINT);
    joint = take(D_JOINT);
    logits = take(m.w->config.d_output);
    if (cursor != arena + rows * per) throw Error("invalid decoder workspace");
    CUDA_CHECK(cudaHostAlloc(&commands,rows*sizeof(*commands),cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&device_commands,commands,0));
    CUDA_CHECK(cudaMalloc(&device_result,rows*sizeof(*device_result)));
    CUDA_CHECK(cudaMallocHost(&host_result,rows*sizeof(*host_result)));
    capacity = rows;
}
void ChunkDecoder::retain(const CudaModel& m, int frames, int chunk) {
    if (inputs.size() >= size_t(capacity) || frames < 0 || frames > m.T_max)
        throw Error("encoder row range outside chunk workspace");
    CUDA_CHECK(cudaMemcpyAsync(encoder + inputs.size() * m.T_max * D_JOINT, m.enc_proj_all,
        size_t(frames) * D_JOINT * sizeof(half), cudaMemcpyDeviceToDevice, m.stream));
    inputs.push_back({frames,chunk});
}
void ChunkDecoder::step(CudaModel& m, int n, bool predict) {
    auto& exec = graphs[n-1][predict];
    auto stream = m.stream;
    if (!exec) {
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        try {
            prepare_rows(device_commands,m,encoder,states,frame_rows,concat,n,predict);
            if (predict) {
                for (int l = 0; l < 2; ++l) {
                    if (l) chunk_concat(states.next_h[0],states.h[1],concat,n,stream);
                    gemm_nt_bias(stream,concat,n,2*D_PRED,m.lstm_combined_w[l],4*D_PRED,
                                 m.lstm_combined_bias[l],gates);
                    chunk_lstm(gates,states.c[l],states.next_h[l],states.next_c[l],n,stream);
                }
                gemm_nn_bias(stream,states.next_h[1],n,D_PRED,m.w->dec_proj_w,D_JOINT,
                             m.w->dec_proj_b,projection);
            }
            add_relu_fp16(frame_rows,projection,joint,n*D_JOINT,stream);
            gemm_nn_bias(stream,joint,n,D_JOINT,m.w->out_proj_w,m.w->config.d_output,
                         m.w->out_proj_b,logits);
            chunk_argmax(logits,device_result,n,m.w->config,stream);
            CUDA_CHECK(cudaMemcpyAsync(host_result,device_result,n*sizeof(*host_result),
                                       cudaMemcpyDeviceToHost,stream));
        } catch (...) {
            cudaStreamEndCapture(stream,&graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
        cudaGraphExec_t captured = nullptr;
        auto status = cudaGraphInstantiate(&captured,graph,0);
        cudaGraphDestroy(graph);
        CUDA_CHECK(status);
        exec = captured;
    }
    CUDA_CHECK(cudaGraphLaunch(exec,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ++iterations;
}
std::string ChunkDecoder::decode(CudaModel& m, TimestampDiagnostics& timing) {
    if (inputs.empty()) return {};
    int rows = inputs.size();
    const auto& cfg = m.w->config;
    const auto vocab = cfg.version == 3 ? VOCAB_V3 : VOCAB_V2;
    std::vector<int> frame(rows), emitted(rows);
    std::vector<std::vector<Decision>> symbols(rows);
    for (int l = 0; l < 2; ++l) {
        CUDA_CHECK(cudaMemsetAsync(states.h[l],0,rows*D_PRED*sizeof(half),m.stream));
        CUDA_CHECK(cudaMemsetAsync(states.c[l],0,rows*D_PRED*sizeof(half),m.stream));
    }
    int live = 0;
    for (int r = 0; r < rows; ++r) {
        commands[r] = {0,cfg.blank_id,0};
        live += inputs[r].length > 0;
    }
    bool predict = true;
    while (live) {
        step(m,rows,predict);
        predict = false;
        for (int r = 0; r < rows; ++r) {
            if (frame[r] >= inputs[r].length) continue;
            const auto [token,duration] = host_result[r];
            const bool symbol = token != cfg.blank_id;
            int start = frame[r];
            if (symbol) ++emitted[r];
            if (duration > 0) { frame[r] += duration; emitted[r] = 0; }
            else if (!symbol || emitted[r] >= 2) { ++frame[r]; emitted[r] = 0; }
            if (trace_decisions) record(inputs[r].chunk,start,token,duration,frame[r]-start);
            if (symbol) symbols[r].push_back({start,token,duration,frame[r]-start});
            bool active = frame[r] < inputs[r].length;
            if (!active) --live;
            commands[r].frame = active ? frame[r] : 0;
            commands[r].commit = active && symbol;
            if (symbol) commands[r].token = token;
            predict |= active && symbol;
        }
    }
    // Preserve transcript and punctuation/source-map order for independent rows.
    std::string text;
    for (int r = 0; r < rows; ++r) {
        const auto input = inputs[r];
        std::vector<int> tokens;
        if (!input.length) continue;
        for (auto [f,t,d,a] : symbols[r]) {
            tokens.push_back(t);
            if (timing.enabled) timing.token(t,vocab[t],input.chunk,f,d,a);
        }
        auto part = detokenize(tokens,vocab,cfg.n_vocab);
        if (!part.empty()) {
            if (!text.empty()) text += ' ';
            text += part;
        }
    }
    inputs.clear();
    return text;
}
}
