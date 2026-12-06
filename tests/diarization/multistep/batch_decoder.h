#pragma once
#include "device_steps.h"
#include <array>
#include <string>
#include <vector>

namespace paraketto {
struct CudaModel;
struct TimestampDiagnostics;
enum class BatchMethod { direct, conditional, fused };

struct BatchDecoder {
    explicit BatchDecoder(BatchMethod selected) : method(selected) {}
    BatchDecoder(const BatchDecoder&) = delete;
    BatchDecoder& operator=(const BatchDecoder&) = delete;
    ~BatchDecoder();

    int width = 1;
    unsigned waits = 0, steps = 0;
    bool trace_steps = false;
    std::vector<std::array<int, 5>> trace;
    void reset_counts();
    std::string decode(CudaModel& model, int length, int chunk, const char* const* vocab,
                       TimestampDiagnostics& timing);

private:
    const BatchMethod method;
    cudaGraphExec_t graphs[2][2][2]{};
    const half* first_lstm_state = nullptr;
    half* rows = nullptr;
    DecoderCursor* cursor = nullptr;
    DecoderDecision* decisions = nullptr;
    DecoderDecision* host = nullptr;
    void replay(CudaModel& model, bool predict);
};
}
