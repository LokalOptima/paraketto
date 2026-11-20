#include "audio_resample.h"
#include "common.h"

extern "C" {
#include <libavutil/error.h>
#include <libavutil/cpu.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <numeric>

namespace paraketto {
namespace {

std::atomic<bool> filter_ready[3]{};

int rate_index(int rate) {
    if (rate == 24000) return 0;
    if (rate == 44100) return 1;
    if (rate == 48000) return 2;
    fail("Need 24, 44.1 or 48 kHz PCM");
}

void check_audio(int result) {
    if (result >= 0) return;
    char message[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(result, message, sizeof(message));
    fail("Audio conversion failed: %s", message);
}

struct Resampler {
    SwrContext* context = nullptr;
    ~Resampler() { swr_free(&context); }
};

} // namespace

std::vector<float> resample_to_16k_cpu(const void* pcm, size_t frames, int rate,
                                     int channels, bool float32) {
    rate_index(rate);
    if (channels != 1 && channels != 2) fail("Need mono or stereo PCM");
    if (!frames) return {};
    if (!pcm || frames > size_t(std::numeric_limits<int>::max()))
        fail("Audio is too long or has no samples");

    // Match ffmpeg -ac 1 -ar 16000 -c:a pcm_s16le, including its default
    // channel matrix, filter, boundary handling, clipping and PCM rounding.
    // Returning normalized int16 values also matches read_wav on that output.
    AVChannelLayout input_layout = AV_CHANNEL_LAYOUT_MONO;
    if (channels == 2) input_layout = AV_CHANNEL_LAYOUT_STEREO;
    AVChannelLayout output_layout = AV_CHANNEL_LAYOUT_MONO;
    Resampler resampler;
    check_audio(swr_alloc_set_opts2(&resampler.context,
        &output_layout, AV_SAMPLE_FMT_S16, 16000,
        &input_layout, float32 ? AV_SAMPLE_FMT_FLT : AV_SAMPLE_FMT_S16, rate,
        0, nullptr));
    check_audio(swr_init(resampler.context));

    constexpr int BLOCK = 65536;
    std::vector<int16_t> converted(BLOCK);
    std::vector<float> output((uint64_t(frames) * 16000 + rate - 1) / rate + BLOCK);
    const size_t frame_bytes = channels * (float32 ? sizeof(float) : sizeof(int16_t));
    size_t written = 0;
    auto convert = [&](const uint8_t** input, int count) {
        uint8_t* destination = reinterpret_cast<uint8_t*>(converted.data());
        int produced = swr_convert(resampler.context, &destination, BLOCK, input, count);
        check_audio(produced);
        if (size_t(produced) > output.size() - written) fail("Audio conversion exceeded output capacity");
        for (int i = 0; i < produced; ++i) output[written + i] = converted[i] / 32768.0f;
        written += produced;
        return produced;
    };
    for (size_t pos = 0; pos < frames; pos += BLOCK) {
        const auto* source = static_cast<const uint8_t*>(pcm) + pos * frame_bytes;
        convert(&source, int(std::min(size_t(BLOCK), frames - pos)));
    }
    // Drain delayed samples so the final fraction of a recording is retained.
    while (convert(nullptr, 0)) {}
    output.resize(written);
    return output;
}

static AudioFilter make_audio_filter(int rate) {
    // Recover the installed library's float coefficients through its public
    // impulse response, avoiding private ABI access or approximate math.
    // Pulse positions cover every input-step residue, separated by >taps.
    const int divisor = std::gcd(rate, 16000);
    const int step = rate / divisor, phases = 16000 / divisor;
    const int taps = rate == 24000 ? 50 : rate == 44100 ? 92 : 100;
    const int left = (taps - 1) / 2;
    int spacing = taps + 1;
    while (std::gcd(spacing, step) != 1) ++spacing;
    const int start = ((taps + step - 1) / step) * step;
    std::vector<float> impulses(start + spacing * (step - 1) + 512);
    for (int i = 0; i < step; ++i) impulses[start + spacing * i] = 1;
    AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
    Resampler resampler;
    check_audio(swr_alloc_set_opts2(&resampler.context, &mono, AV_SAMPLE_FMT_FLT, 16000,
        &mono, AV_SAMPLE_FMT_FLT, rate, 0, nullptr));
    int64_t filter_size, phase_shift, exact_rational;
    double cutoff;
    check_audio(av_opt_get_int(resampler.context, "filter_size", 0, &filter_size));
    check_audio(av_opt_get_int(resampler.context, "phase_shift", 0, &phase_shift));
    check_audio(av_opt_get_int(resampler.context, "exact_rational", 0, &exact_rational));
    check_audio(av_opt_get_double(resampler.context, "cutoff", 0, &cutoff));
    if (filter_size != 32 || phase_shift != 10 || exact_rational != 1 ||
        (cutoff != 0 && cutoff != 0.97))
        fail("Unsupported FFmpeg filter defaults for GPU audio conversion");
    check_audio(swr_init(resampler.context));
    std::vector<float> response(impulses.size());
    const uint8_t* input = reinterpret_cast<const uint8_t*>(impulses.data());
    uint8_t* destination = reinterpret_cast<uint8_t*>(response.data());
    int produced = swr_convert(resampler.context, &destination, int(response.size()),
                                &input, int(impulses.size()));
    check_audio(produced);
    AudioFilter result;
    result.coefficients.resize(taps * phases);
    std::vector<bool> seen(taps * phases);
    for (int i = 0; i < step; ++i) {
        int impulse = start + spacing * i;
        int first = ((impulse + left - taps + 1) * phases + step - 1) / step;
        int last = ((impulse + left + 1) * phases - 1) / step;
        if (last >= produced) fail("Incomplete FFmpeg impulse response");
        for (int j = first; j <= last; ++j) {
            int tap = impulse - j * step / phases + left;
            int phase = j * step % phases;
            result.coefficients[tap * phases + phase] = response[j];
            seen[tap * phases + phase] = true;
        }
    }
    if (std::find(seen.begin(), seen.end(), false) != seen.end()) fail("Incomplete audio filter response");
    int flags = av_get_cpu_flags();
    result.lanes = (flags & AV_CPU_FLAG_AVX) && !(flags & AV_CPU_FLAG_AVXSLOW) ? 8 : 4;
    result.fused = result.lanes == 8 && (flags & AV_CPU_FLAG_FMA3);
    if (flags & AV_CPU_FLAG_FMA4) { result.lanes = 4; result.fused = true; }
    if (!(flags & AV_CPU_FLAG_SSE)) { result.lanes = 2; result.fused = false; }
    return result;
}

const AudioFilter& ffmpeg_audio_filter(int rate) {
    if (rate == 24000) {
        static const auto filter = make_audio_filter(24000);
        filter_ready[0].store(true, std::memory_order_release);
        return filter;
    }
    if (rate == 44100) {
        static const auto filter = make_audio_filter(44100);
        filter_ready[1].store(true, std::memory_order_release);
        return filter;
    }
    if (rate == 48000) {
        static const auto filter = make_audio_filter(48000);
        filter_ready[2].store(true, std::memory_order_release);
        return filter;
    }
    fail("Need 24, 44.1 or 48 kHz PCM");
}

// Measured on i7-12700 / RTX 5070 Ti with tests/bench_audio_dispatch.cpp:
// forced paths include allocation, transfers, synchronization, and cleanup.
// Fresh-process runs also include lazy CUDA loading and coefficient extraction.
// These are hardware-tuned defaults, not a runtime calibration that would add
// latency to short clips. Rebenchmark when changing hardware or either backend.
size_t audio_gpu_min_frames(int rate, int channels, bool float32) {
    int index = rate_index(rate);
    if (channels != 1 && channels != 2) fail("Need mono or stereo PCM");
    bool ready = filter_ready[index].load(std::memory_order_acquire);
    int milliseconds;
    if (rate == 24000) {
        milliseconds = ready ? (channels == 1 ? 2250 : 1250)
                             : (channels == 1 ? 6000 : 3000);
    } else if (rate == 44100) {
        milliseconds = ready ? (channels == 1 ? 1250 : (float32 ? 750 : 625))
                             : (channels == 1 ? 10000 : 2500);
    } else {
        milliseconds = ready ? (channels == 1 ? 1250 : (float32 ? 750 : 625))
                             : (channels == 1 ? 12000 : 3000);
    }
    return size_t(rate) * milliseconds / 1000;
}

std::vector<float> resample_to_16k(const void* pcm, size_t frames, int rate,
                                  int channels, bool float32) {
    return frames < audio_gpu_min_frames(rate, channels, float32)
        ? resample_to_16k_cpu(pcm, frames, rate, channels, float32)
        : resample_to_16k_gpu(pcm, frames, rate, channels, float32);
}

} // namespace paraketto
