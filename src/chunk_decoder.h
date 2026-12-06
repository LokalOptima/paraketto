#pragma once
#include "conformer.h"
#include "timestamps.h"
#include <array>
#include <string>
#include <vector>

namespace paraketto {
struct RowCommand { int frame, token, commit; };
struct RecurrentBuffers {
    half *h[2], *c[2], *next_h[2], *next_c[2];
};

struct ChunkDecoder {
    using Decision = std::array<int,4>; // source frame, token, predicted duration, actual advance
    std::vector<std::vector<Decision>> trace;
    int width = 1, iterations = 0;
    bool collecting = false, trace_decisions = false;
    void reset();
    void reserve(const CudaModel& model, int rows);
    void retain(const CudaModel& model, int frames, int chunk);
    std::string decode(CudaModel& model, TimestampDiagnostics& timing);
    void record(int chunk, int frame, int token, int duration, int advance);
    ChunkDecoder() = default;
    ChunkDecoder(const ChunkDecoder&) = delete;
    ChunkDecoder& operator=(const ChunkDecoder&) = delete;
    ~ChunkDecoder();

private:
    void release();
    struct Input { int length, chunk; };
    std::vector<Input> inputs;
    // At most 64 batch widths, each with a prediction and a reuse graph.
    std::array<std::array<cudaGraphExec_t, 2>, 64> graphs{};
    RowCommand* commands = nullptr;
    RowCommand* device_commands = nullptr;
    int2 *host_result = nullptr, *device_result = nullptr;
    half *arena = nullptr, *encoder = nullptr, *frame_rows = nullptr, *concat = nullptr;
    half *gates = nullptr, *projection = nullptr, *joint = nullptr, *logits = nullptr;
    RecurrentBuffers states{};
    int capacity = 0;
    void step(CudaModel& model, int rows, bool predict);
};
}
