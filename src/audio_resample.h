// FFmpeg-equivalent conversion of 44.1 kHz PCM to 16 kHz mono.
#pragma once

#include <cstddef>
#include <vector>

namespace paraketto {

// Input is host PCM: one or two channels of int16 or float32. Output matches
// ffmpeg -ac 1 -ar 16000 -c:a pcm_s16le, normalized to float for inference.
std::vector<float> resample_44k_to_16k(const void* pcm, size_t frames,
                                     int channels, bool float32);

std::vector<float> resample_44k_to_16k_cpu(const void* pcm, size_t frames,
                                         int channels, bool float32);
std::vector<float> resample_44k_to_16k_gpu(const void* pcm, size_t frames,
                                         int channels, bool float32);

struct AudioFilter {
    std::vector<float> coefficients;
    int lanes = 8;
    bool fused = true;
};
const AudioFilter& ffmpeg_audio_filter();

} // namespace paraketto
