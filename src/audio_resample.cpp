#include "audio_resample.h"
#include "common.h"

extern "C" {
#include <libavutil/error.h>
#include <libavutil/cpu.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <cstdint>
#include <limits>

namespace paraketto {
namespace {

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

std::vector<float> resample_44k_to_16k_cpu(const void* pcm, size_t frames,
                                     int channels, bool float32) {
    if (channels != 1 && channels != 2) fail("Need mono or stereo PCM");
    if (!frames) return {};
    if (!pcm || frames > size_t(std::numeric_limits<int>::max()))
        fail("44.1 kHz audio is too long or has no samples");

    // Match ffmpeg -ac 1 -ar 16000 -c:a pcm_s16le, including its default
    // channel matrix, filter, boundary handling, clipping and PCM rounding.
    // Returning normalized int16 values also matches read_wav on that output.
    AVChannelLayout input_layout = AV_CHANNEL_LAYOUT_MONO;
    if (channels == 2) input_layout = AV_CHANNEL_LAYOUT_STEREO;
    AVChannelLayout output_layout = AV_CHANNEL_LAYOUT_MONO;
    Resampler resampler;
    check_audio(swr_alloc_set_opts2(&resampler.context,
        &output_layout, AV_SAMPLE_FMT_S16, 16000,
        &input_layout, float32 ? AV_SAMPLE_FMT_FLT : AV_SAMPLE_FMT_S16, 44100,
        0, nullptr));
    check_audio(swr_init(resampler.context));

    constexpr int BLOCK = 65536;
    std::vector<int16_t> converted(BLOCK);
    std::vector<float> output((uint64_t(frames) * 160 + 440) / 441 + BLOCK);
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

const AudioFilter& ffmpeg_audio_filter() {
    static const AudioFilter filter = [] {
        // Recover the installed library's float coefficients through its public
        // impulse response, avoiding private ABI access or approximate math.
        // Pulses are separated by >92 samples and cover every phase/tap pair.
        constexpr int phases = 160, taps = 92, left = 45;
        std::vector<float> impulses(441 + 442 * 440 + 512);
        for (int i = 0; i < 441; ++i) impulses[441 + 442 * i] = 1;
        AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
        Resampler resampler;
        check_audio(swr_alloc_set_opts2(&resampler.context, &mono, AV_SAMPLE_FMT_FLT, 16000,
            &mono, AV_SAMPLE_FMT_FLT, 44100, 0, nullptr));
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
        result.coefficients.resize(96 * phases);
        std::vector<bool> seen(taps * phases);
        for (int i = 0; i < 441; ++i) {
            int impulse = 441 + 442 * i;
            int first = ((impulse + left - taps + 1) * phases + 440) / 441;
            int last = ((impulse + left + 1) * phases - 1) / 441;
            if (last >= produced) fail("Incomplete FFmpeg impulse response");
            for (int j = first; j <= last; ++j) {
                int tap = impulse - j * 441 / phases + left;
                int phase = j * 441 % phases;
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
    }();
    return filter;
}

std::vector<float> resample_44k_to_16k(const void* pcm, size_t frames,
                                     int channels, bool float32) {
    return resample_44k_to_16k_gpu(pcm, frames, channels, float32);
}

} // namespace paraketto
