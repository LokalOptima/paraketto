#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace paraketto::diarization {

// Immutable after initialization. The caller owns stream and device buffers.
// The dense host filterbank is [128 mel bands,257 FFT bins] in row-major order.
class Frontend {
  public:
    Frontend() = default;
    Frontend(const Frontend &) = delete;
    Frontend &operator=(const Frontend &) = delete;
    ~Frontend();

    cudaError_t init(const float *filterbank);

    // One output row per 160 samples; first_center is relative to pcm[0].
    // The supplied PCM spans the true boundaries or includes at least 201 samples
    // of left context and 200 of right context beyond the requested centers.
    // Outside the span the pre-emphasized signal is zero. At its first sample
    // the filter starts with y[0]=x[0]. Outputs remain device-resident.
    // An optional second bank reuses the same spectrum; its frames MUST have the
    // same input, center, window, and padding. It receives raw log-mels too.
    cudaError_t compute(const float *pcm, int64_t samples, int64_t first_center, int frames,
                        float *mel, cudaStream_t stream, const Frontend *second = nullptr,
                        float *second_mel = nullptr) const;

    static constexpr int bins = 128;
    static constexpr int fft_bins = 257;
    static constexpr int hop = 160;

  private:
    struct Tables;
    Tables *tables_ = nullptr;
};

} // namespace paraketto::diarization
