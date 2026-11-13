// Checks for the production FFmpeg converter and both WAV entry points.
#include "wav.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace paraketto;
constexpr double PI = 3.14159265358979323846;

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static std::vector<float> tone(size_t frames, double hz) {
    std::vector<float> samples(frames);
    for (size_t i = 0; i < frames; ++i) samples[i] = float(0.5 * sin(2 * PI * hz * i / 44100));
    return samples;
}

template<typename T>
static void append(std::string& bytes, T value) {
    bytes.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

static std::string wav_bytes(const void* pcm, uint32_t bytes, int rate, int channels, bool floats) {
    std::string wav = "RIFF";
    append(wav, uint32_t(bytes + 36));
    wav += "WAVEfmt ";
    append(wav, uint32_t(16));
    append(wav, uint16_t(floats ? 3 : 1));
    append(wav, uint16_t(channels));
    append(wav, uint32_t(rate));
    append(wav, uint32_t(rate * channels * (floats ? 4 : 2)));
    append(wav, uint16_t(channels * (floats ? 4 : 2)));
    append(wav, uint16_t(floats ? 32 : 16));
    wav += "data";
    append(wav, bytes);
    wav.append(static_cast<const char*>(pcm), bytes);
    return wav;
}

static void signal_checks() {
    // Check continuity over many conversion blocks against a continuous tone.
    // Exact sample/rounding comparisons live in test_audio_ffmpeg.py.
    auto input = tone(44100 * 70 + 17, 1000);
    auto out = resample_44k_to_16k(input.data(), input.size(), 1, true);
    require(std::abs(double(out.size()) - input.size() * 160.0 / 441) < 2,
            "wrong fractional tail duration"); // exact tail behavior is checked against FFmpeg
    double max_error = 0;
    for (size_t i = (1 << 20) - 256; i < (1 << 20) + 256; ++i)
        max_error = std::max(max_error, std::abs(out[i] - 0.5 * sin(2 * PI * 1000 * i / 16000)));
    require(max_error < 0.0001, "block boundary gap, overlap, or phase reset");
    printf("block boundary max error %.9f\n", max_error);

    std::vector<int16_t> stereo(44100 * 2);
    for (size_t i = 0; i < stereo.size(); i += 2) {
        stereo[i] = int16_t((i * 257) % 65535 - 32767);
        stereo[i + 1] = -stereo[i];
    }
    out = resample_44k_to_16k(stereo.data(), stereo.size() / 2, 2, false);
    for (float x : out) require(x == 0, "stereo is not averaged");
    std::fill(stereo.begin(), stereo.end(), int16_t(16384));
    out = resample_44k_to_16k(stereo.data(), stereo.size() / 2, 2, false);
    for (size_t i = 128; i < out.size() - 128; ++i)
        require(std::abs(out[i] - 0.5f) < 1e-6f, "PCM scale or DC gain changed");

    for (size_t frames : {size_t(1), size_t(2), size_t(17), size_t(440), size_t(441), size_t(442)}) {
        std::vector<float> silence(frames * 2);
        out = resample_44k_to_16k(silence.data(), frames, 2, true);
        require(out.size() <= (frames * 160 + 440) / 441, "short input sample count");
        for (float x : out) require(x == 0, "silence is not finite zero");
    }
    require(resample_44k_to_16k(nullptr, 0, 1, false).empty(), "empty conversion");
}

static void parser_checks() {
    std::vector<int16_t> pcm(88200, 8192);
    auto bytes = wav_bytes(pcm.data(), pcm.size() * 2, 44100, 2, false);
    auto from_memory = read_wav_from_memory(bytes.data(), bytes.size());
    require(from_memory.sample_rate == 16000 && from_memory.samples.size() == 16000, "44.1k stereo loader");
    char path[] = "/tmp/paraketto-wav-test-XXXXXX";
    int fd = mkstemp(path);
    require(fd >= 0, "test file creation");
    require(write(fd, bytes.data(), bytes.size()) == ssize_t(bytes.size()), "test file write");
    close(fd);
    auto from_file = read_wav(path);
    unlink(path);
    require(from_file.samples == from_memory.samples, "file/upload decoding differs");

    for (int rate : {16000, 24000, 44100}) {
        for (int channels : {1, 2}) {
            for (bool floats : {false, true}) {
                std::vector<float> samples(rate * channels, 0.25f);
                std::vector<int16_t> integers(rate * channels, 8192);
                auto f = floats ? wav_bytes(samples.data(), samples.size() * 4, rate, channels, true)
                                : wav_bytes(integers.data(), integers.size() * 2, rate, channels, false);
                auto decoded = read_wav_from_memory(f.data(), f.size());
                require(decoded.sample_rate == 16000 && decoded.samples.size() == 16000, "WAV rate/channels");
                require(std::abs(decoded.samples[8000] - 0.25f) < 0.001, "PCM scaling");
            }
        }
    }
    std::vector<int16_t> native = {-32768, -12345, 0, 12345, 32767};
    auto native_wav = wav_bytes(native.data(), native.size() * 2, 16000, 1, false);
    auto decoded = read_wav_from_memory(native_wav.data(), native_wav.size());
    for (size_t i = 0; i < native.size(); ++i)
        require(decoded.samples[i] == native[i] / 32768.0f, "16k PCM regression");

    // Invalid uploads must be rejected before conversion or sample allocation.
    auto reject = [](const std::string& input) {
        require(read_wav_from_memory(input.data(), input.size()).samples.empty(), "accepted malformed WAV");
    };
    reject(bytes.substr(0, bytes.size() - 1));
    auto broken = bytes;
    uint32_t large = 0xffffffffu;
    memcpy(broken.data() + 40, &large, 4);
    reject(broken);
    broken = bytes;
    uint32_t short_fmt = 2;
    memcpy(broken.data() + 16, &short_fmt, 4);
    reject(broken);
    broken = bytes;
    broken[32] = 2; // stereo frame declared as two bytes
    reject(broken);
    reject(wav_bytes(pcm.data(), 6, 44100, 2, false)); // incomplete stereo frame
    reject(wav_bytes(pcm.data(), 100, 48000, 1, false));
    reject(wav_bytes(pcm.data(), 100, 44100, 3, false));

    // Valid unknown chunks, including empty and odd-sized chunks, are skipped.
    broken = bytes;
    std::string extra = "JUNK";
    append(extra, uint32_t(0));
    extra += "JUNK";
    append(extra, uint32_t(1));
    extra += std::string("x\0", 2);
    broken.insert(12, extra);
    uint32_t riff_size = broken.size() - 8;
    memcpy(broken.data() + 4, &riff_size, 4);
    require(read_wav_from_memory(broken.data(), broken.size()).samples == from_memory.samples,
            "ancillary chunk parsing");
}

int main() {
    try {
        signal_checks();
        parser_checks();
        puts("Audio conversion checks passed");
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
