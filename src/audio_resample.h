// FFmpeg-equivalent conversion of 24/44.1/48 kHz PCM to 16 kHz mono.
#pragma once

#include <cstddef>
#include <vector>

namespace paraketto {

// Input is host PCM: one or two channels of int16 or float32. Both backends
// match ffmpeg -ac 1 -ar 16000 -c:a pcm_s16le, normalized to float for inference.
// Automatic dispatch uses measured duration thresholds; 16 kHz bypasses this API.
std::vector<float> resample_to_16k(const void* pcm, size_t frames, int rate,
                                  int channels, bool float32);
// The cutoff drops after this rate's coefficients have been initialized.
size_t audio_gpu_min_frames(int rate, int channels, bool float32);

// Explicit backends for reference checks and transfer-inclusive benchmarks.
// The CUDA entry point requires at least 128 frames and never falls back to CPU.
std::vector<float> resample_to_16k_cpu(const void* pcm, size_t frames, int rate,
                                      int channels, bool float32);
std::vector<float> resample_to_16k_gpu(const void* pcm, size_t frames, int rate,
                                      int channels, bool float32);

struct AudioFilter {
    std::vector<float> coefficients;
    int lanes = 8;
    bool fused = true;
};
const AudioFilter& ffmpeg_audio_filter(int rate);

} // namespace paraketto
