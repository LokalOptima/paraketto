#include "batch_decoder.h"
#include "conformer.h"
#include "common.h"
#include "kernels.h"
#include "timestamps.h"
#include "vocab.h"
#include <stdexcept>

namespace paraketto {

BatchDecoder::~BatchDecoder() {
    for (auto& width_graphs : graphs)
        for (auto& parity_graphs : width_graphs)
            for (auto graph : parity_graphs)
                if (graph) cudaGraphExecDestroy(graph);
    if (cursor) cudaFree(cursor);
    if (decisions) cudaFree(decisions);
    if (host) cudaFreeHost(host);
    if (rows) cudaFree(rows);
}

void BatchDecoder::reset_counts() {
    waits = steps = 0;
    trace.clear();
}

// Append the kernels from a straight-line stream capture after a given node.
// A conditional node has its own body graph and uses the same capture helper.
template<class Body>
static cudaGraphNode_t append(cudaStream_t stream, cudaGraph_t graph, cudaGraphNode_t parent, Body body) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, graph, parent ? &parent : nullptr,
                                             nullptr, parent ? 1 : 0, cudaStreamCaptureModeThreadLocal));
    cudaGraphNode_t tail = nullptr;
    try {
        body();
        const cudaGraphNode_t* deps = nullptr;
        size_t count = 0;
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, nullptr, &count));
        if (count != 1) throw std::logic_error("Expected one tail on the decoder capture stream");
        tail = deps[0];
    } catch (...) {
        cudaStreamEndCapture(stream, nullptr);
        throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, nullptr));
    return tail;
}

void BatchDecoder::replay(CudaModel& m, bool predict_first) {
    auto& exec = graphs[width == 4][m.lstm_h[0] != first_lstm_state][predict_first];
    if (!exec) {
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaGraphCreate(&graph, 0));
        try {
            cudaGraphConditionalHandle condition[4]{};
            const bool dynamic = method != BatchMethod::direct;
            const bool fused = method == BatchMethod::fused;
            if (dynamic) {
                for (int i = 1; i < width; ++i)
                    CUDA_CHECK(cudaGraphConditionalHandleCreate(&condition[i], graph));
            }
            cudaGraphNode_t tail = nullptr;
            for (int i = 0; i < width; ++i) {
                const bool predict = i > 0 || predict_first;
                if (!fused || (i == 0 && predict_first)) {
                    tail = append(m.stream, graph, tail, [&] {
                        if (!fused) gather_decoder_inputs(cursor, m.enc_proj_all, m.w->embed_w, rows, predict, m.stream);
                        if (predict && (!dynamic || i == 0)) m.run_decoder(rows + D_JOINT, 0, rows, true, false);
                    });
                }
                if (dynamic && i > 0) {
                    cudaGraphNodeParams node{};
                    node.type = cudaGraphNodeTypeConditional;
                    node.conditional.handle = condition[i];
                    node.conditional.type = cudaGraphCondTypeIf;
                    node.conditional.size = 1;
                    cudaGraphNode_t branch;
                    CUDA_CHECK(cudaGraphAddNode(&branch, graph, &tail, nullptr, 1, &node));
                    append(m.stream, node.conditional.phGraph_out[0], nullptr, [&] {
                        m.run_decoder(rows + D_JOINT, 0, rows, true, false);
                    });
                    tail = branch;
                }
                tail = append(m.stream, graph, tail, [&] {
                    m.run_decoder(rows + D_JOINT, 0, rows, false);
                    const auto next = i + 1 < width ? condition[i + 1] : 0;
                    if (fused) {
                        select_and_advance(cursor, m.joint_out, m.w->config.n_vocab, m.w->config.d_output, decisions + i,
                            m.enc_proj_all, m.w->embed_w, rows, m.w->config.blank_id, m.lstm_h[0], m.lstm_c[0],
                            m.lstm_h[1], m.lstm_c[1], m.lstm_h_out[0], m.lstm_c_out[0], m.lstm_h_out[1],
                            m.lstm_c_out[1], next, m.stream);
                    } else {
                        dual_argmax_fp16(m.joint_out, m.argmax_out, m.w->config.n_vocab, m.w->config.d_output, m.stream);
                        finish_decoder_decision(cursor, m.argmax_out, decisions + i, m.w->config.blank_id,
                            m.lstm_h[0], m.lstm_c[0], m.lstm_h[1], m.lstm_c[1], m.lstm_h_out[0], m.lstm_c_out[0],
                            m.lstm_h_out[1], m.lstm_c_out[1], next, m.stream);
                    }
                });
            }
            append(m.stream, graph, tail, [&] {
                CUDA_CHECK(cudaMemcpyAsync(host, decisions, width * sizeof(*host), cudaMemcpyDeviceToHost, m.stream));
            });
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        } catch (...) {
            cudaGraphDestroy(graph);
            throw;
        }
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaGraphLaunch(exec, m.stream));
    CUDA_CHECK(cudaStreamSynchronize(m.stream));
    ++waits;
}

std::string BatchDecoder::decode(CudaModel& m, int length, int chunk, const char* const* vocab,
                                 TimestampDiagnostics& timing) {
    if (width != 2 && width != 4) throw std::invalid_argument("Expected two or four decoder steps");
    if (!m.reuse_prediction_after_blank) throw std::logic_error("The multi-step benchmark requires predictor reuse");
    if (!length) return {};
    if (!cursor) CUDA_CHECK(cudaMalloc(&cursor, sizeof(*cursor)));
    if (!decisions) CUDA_CHECK(cudaMalloc(&decisions, 4 * sizeof(*decisions)));
    if (!host) CUDA_CHECK(cudaMallocHost(&host, 4 * sizeof(*host)));
    if (!rows) CUDA_CHECK(cudaMalloc(&rows, (D_JOINT + D_PRED) * sizeof(half)));
    if (!first_lstm_state) first_lstm_state = m.lstm_h[0];
    reset_decoder_cursor(cursor, length, m.w->config.blank_id, m.stream);
    if (method == BatchMethod::fused)
        gather_decoder_inputs(cursor, m.enc_proj_all, m.w->embed_w, rows, true, m.stream);

    std::vector<int> tokens;
    int frame = 0;
    bool predict = true;
    while (frame < length) {
        replay(m, predict);
        for (int i = 0; i < width && frame < length; ++i) {
            const auto& d = host[i];
            if (d.frame != frame || d.token < 0 || d.token >= m.w->config.n_vocab)
                throw std::runtime_error("Invalid device decoder decision");
            ++steps;
            if (trace_steps) trace.push_back({chunk, frame, d.token, d.duration, d.advance});
            predict = d.token != m.w->config.blank_id;
            if (predict) {
                tokens.push_back(d.token);
                if (timing.enabled) timing.token(d.token, vocab[d.token], chunk, frame, d.duration, d.advance);
            }
            frame += d.advance;
        }
    }
    return detokenize(tokens, vocab, m.w->config.n_vocab);
}
}
