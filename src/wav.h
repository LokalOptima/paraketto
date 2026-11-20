// wav.h — WAV reader: 16/24/44.1/48 kHz, mono/stereo, int16/float32.
#pragma once

#include "common.h"      // fail(): read_wav throws paraketto::Error
#include "audio_resample.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace paraketto {

struct WavData {
    std::vector<float> samples;
    int sample_rate = 0;
};

// Shared WAV chunk parser: extracts fmt and data from a chunk stream.
// Returns false if required chunks are missing or format is unsupported.
struct WavFmt {
    uint16_t audio_format = 0, num_channels = 0, bits_per_sample = 0;
    uint16_t block_align = 0;
    uint32_t sample_rate = 0, data_size = 0;
    const char* data_ptr = nullptr;  // only set by memory parser
};

// Convert raw PCM samples to float based on format info.
// Returns empty WavData on unsupported format.
static inline WavData wav_decode_samples(const WavFmt& fmt, const char* raw_data) {
    WavData wav;
    const bool int16 = fmt.audio_format == 1 && fmt.bits_per_sample == 16;
    const bool float32 = fmt.audio_format == 3 && fmt.bits_per_sample == 32;
    if ((!int16 && !float32) || !raw_data || !fmt.data_size ||
        (fmt.num_channels != 1 && fmt.num_channels != 2) ||
        (fmt.sample_rate != 16000 && fmt.sample_rate != 24000 &&
         fmt.sample_rate != 44100 && fmt.sample_rate != 48000))
        return {};
    const size_t frame_bytes = size_t(fmt.num_channels) * (fmt.bits_per_sample / 8);
    if (fmt.block_align != frame_bytes || fmt.data_size % frame_bytes) return {};
    const size_t frames = fmt.data_size / frame_bytes;
    if (frames > size_t(std::numeric_limits<int>::max())) return {};
    wav.sample_rate = fmt.sample_rate;
    if (fmt.sample_rate != 16000) {
        wav.samples = resample_to_16k(raw_data, frames, fmt.sample_rate, fmt.num_channels, float32);
        wav.sample_rate = 16000;
        return wav;
    }
    wav.samples.resize(frames);
    if (int16 && fmt.num_channels == 1) {
        // Preserve the vectorizable native-mono path used by existing clips.
        for (size_t i = 0; i < frames; ++i) {
            int16_t sample;
            memcpy(&sample, raw_data + i * sizeof(sample), sizeof(sample));
            wav.samples[i] = sample / 32768.0f;
        }
    } else if (float32 && fmt.num_channels == 1) {
        memcpy(wav.samples.data(), raw_data, fmt.data_size);
    } else {
        for (size_t i = 0; i < frames; ++i) {
            float value = 0;
            for (int ch = 0; ch < fmt.num_channels; ++ch) {
                size_t offset = (i * fmt.num_channels + ch) * (fmt.bits_per_sample / 8);
                if (int16) {
                    int16_t sample;
                    memcpy(&sample, raw_data + offset, sizeof(sample));
                    value += sample / 32768.0f;
                } else {
                    float sample;
                    memcpy(&sample, raw_data + offset, sizeof(sample));
                    value += sample;
                }
            }
            wav.samples[i] = value / fmt.num_channels;
        }
    }
    return wav;
}

static inline WavData read_wav_from_memory(const char* buf, size_t len) {
    if (!buf || len < 44) return {};
    if (memcmp(buf, "RIFF", 4) || memcmp(buf + 8, "WAVE", 4)) return {};
    uint32_t riff_size;
    memcpy(&riff_size, buf + 4, sizeof(riff_size));
    const uint64_t end = uint64_t(riff_size) + 8;
    if (end > len || end < 44) return {};
    WavFmt fmt;
    bool have_fmt = false, have_data = false;
    size_t pos = 12;
    while (pos < end) {
        if (end - pos < 8) return {};
        const char* id = buf + pos;
        uint32_t sz; memcpy(&sz, buf + pos + 4, 4);
        pos += 8;
        if (sz > end - pos) return {};
        if (!memcmp(id, "fmt ", 4)) {
            if (have_fmt || sz < 16) return {};
            have_fmt = true;
            memcpy(&fmt.audio_format, buf + pos, 2);
            memcpy(&fmt.num_channels, buf + pos + 2, 2);
            memcpy(&fmt.sample_rate, buf + pos + 4, 4);
            memcpy(&fmt.block_align, buf + pos + 12, 2);
            memcpy(&fmt.bits_per_sample, buf + pos + 14, 2);
        } else if (!memcmp(id, "data", 4)) {
            if (have_data) return {};
            have_data = true;
            fmt.data_size = sz; fmt.data_ptr = buf + pos;
        }
        pos += size_t(sz) + (sz & 1); // RIFF chunks are padded to even bytes.
        if (pos > end) return {};
    }
    if (!have_fmt || !have_data) return {};
    return wav_decode_samples(fmt, fmt.data_ptr);
}

static inline WavData read_wav(const std::string& path) {
    // Map the original PCM rather than allocate/copy multi-hour stereo input.
    // The converter processes bounded blocks; only the 16 kHz mono output
    // needs a full-size allocation. The original recording is never modified.
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("Cannot open WAV: %s", path.c_str());
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 44) {
        close(fd);
        fail("Invalid WAV: %s", path.c_str());
    }
    struct Mapping {
        void* data;
        size_t size;
        ~Mapping() { if (data != MAP_FAILED) munmap(data, size); }
    } mapping{mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0), size_t(st.st_size)};
    close(fd);
    if (mapping.data == MAP_FAILED) fail("Cannot map WAV: %s", path.c_str());
    auto wav = read_wav_from_memory(static_cast<const char*>(mapping.data), mapping.size);
    if (wav.sample_rate != 16000)
        fail("Invalid WAV (need 16/24/44.1/48 kHz mono or stereo, int16/float32): %s", path.c_str());
    return wav;
}

} // namespace paraketto
