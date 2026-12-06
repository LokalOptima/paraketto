#pragma once

#include <cuda_runtime_api.h>
#include <memory>
#include <string>

namespace paraketto::diarization {

struct CacheScoring;

// FP16 expands only the 124 transformer matrices from the original Q8 weights.
enum class SortformerProjection { q8, cutlass_fp16 };

// Executes one V3 Sortformer window, including any cache and lookaround rows.
// Device workspace is private to this instance. Order calls on the same stream,
// or establish an event dependency before changing streams.
class SortformerWindow {
public:
    explicit SortformerWindow(const std::string& gguf_path,
                              SortformerProjection projection = SortformerProjection::q8);
    ~SortformerWindow();
    SortformerWindow(const SortformerWindow&) = delete;
    SortformerWindow& operator=(const SortformerWindow&) = delete;

    const float* learned_silence() const; // device [512]
    const float* mel_filterbank() const;  // host [128,257], valid for model lifetime
    const CacheScoring& scoring() const;

    // Preallocate scratch at the maximum expected shape before CUDA Graph
    // capture. Captured pointers and the window shape must remain fixed on replay.
    void reserve(int max_mel_frames, int max_state_frames);

    // All pointers are device float32, row-major. mel is [mel_frames,128].
    // state is [state_frames,512], speaker-cache rows followed by FIFO rows.
    // embeddings is [ceil(mel_frames/8),512]; probabilities is
    // [(state_frames + ceil(mel_frames/8))*8,8]. Caller crops emitted frames.
    void forward(const float* mel, int mel_frames, const float* state, int state_frames,
                 float* embeddings, float* probabilities, cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace paraketto::diarization
