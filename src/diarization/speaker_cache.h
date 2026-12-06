#pragma once

#include <cuda_runtime_api.h>
#include <memory>

namespace paraketto::diarization {
struct CacheScoring {
    int silence_rows_per_speaker = 3;
    float probability_floor = 0.25f;
    float latest_boost = 0.05f;
    float strong_rate = 0.75f;
    float weak_rate = 1.5f;
    float min_positive_rate = 0.5f;
};

// The v3-offline preset emits up to 264 coarse frames per window, with no FIFO.
// A session uses one CUDA stream for all reads and updates of its cache.
class SpeakerCache {
public:
    explicit SpeakerCache(CacheScoring scoring);
    ~SpeakerCache();
    SpeakerCache(const SpeakerCache&) = delete;
    SpeakerCache& operator=(const SpeakerCache&) = delete;
    void reset();
    int frames() const;
    const float* embeddings() const; // [frames(), 512], device
    // All pointers are on the device. Native probabilities include the previous
    // cache and both contexts. Embeddings include only the current window.
    void update(const float* embeddings, const float* native_probabilities,
                const float* learned_silence, int window_frames,
                int left_context, int right_context, cudaStream_t stream);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
