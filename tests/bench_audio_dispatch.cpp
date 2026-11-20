// Warm-context wall times, including allocation, transfers, synchronization,
// and cleanup. Explicit backends cannot silently take the automatic fallback.
#include "audio_resample.h"
#include "common.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace paraketto;
using Clock = std::chrono::steady_clock;

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

int main(int argc, char** argv) {
    CUDA_CHECK(cudaFree(0));
    // Fresh process: cpu|gpu|auto RATE CHANNELS FLOAT32 SECONDS. Each backend
    // must be measured in its own process so the first call cannot warm the next.
    // CUDA context creation is shared with inference and excluded here.
    if (argc == 6) {
        std::string mode = argv[1];
        if (mode != "cpu" && mode != "gpu" && mode != "auto") return 1;
        int rate = std::stoi(argv[2]), channels = std::stoi(argv[3]);
        bool floats = std::stoi(argv[4]);
        size_t frames = size_t(std::stod(argv[5]) * rate) + 7;
        std::vector<float> fp32(frames * channels, 0.25f);
        std::vector<int16_t> pcm(frames * channels, 8192);
        const void* input = floats ? static_cast<const void*>(fp32.data()) : pcm.data();
        auto start = Clock::now();
        auto out = mode == "cpu" ? resample_to_16k_cpu(input, frames, rate, channels, floats)
                 : mode == "gpu" ? resample_to_16k_gpu(input, frames, rate, channels, floats)
                                  : resample_to_16k(input, frames, rate, channels, floats);
        double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        auto reference = resample_to_16k_cpu(input, frames, rate, channels, floats);
        if (out != reference) return 1;
        printf("{\"rate\":%d,\"channels\":%d,\"float32\":%s,\"seconds\":%.3f,\"backend\":\"%s\",\"first_us\":%.3f}\n",
               rate, channels, floats ? "true" : "false", double(frames) / rate, mode.c_str(), us);
        return 0;
    }
    if (argc != 1 && argc != 2) return 1;
    int selected_rate = argc == 2 ? std::stoi(argv[1]) : 0;
    if (selected_rate && selected_rate != 24000 && selected_rate != 44100 && selected_rate != 48000) return 1;
    for (int rate : {24000, 44100, 48000}) {
        if (selected_rate && rate != selected_rate) continue;
        // CUDA's output-length query initializes libswresample before extracting
        // coefficients. Exclude that shared first-use library cost here too.
        std::vector<int16_t> silence(4096);
        resample_to_16k_cpu(silence.data(), silence.size(), rate, 1, false);
        auto setup_start = Clock::now();
        ffmpeg_audio_filter(rate);
        fprintf(stderr, "rate=%d first coefficient setup %.3f us\n", rate,
                std::chrono::duration<double, std::micro>(Clock::now() - setup_start).count());
        // Warm the largest allocation as well as the kernels. Otherwise glibc's
        // adaptive mmap threshold makes early (small) cases pay mmap/munmap on
        // every call, while later cases reuse heap storage and appear faster.
        std::vector<float> warmup(size_t(rate) * 60 * 2);
        resample_to_16k_cpu(warmup.data(), warmup.size() / 2, rate, 2, true);
        resample_to_16k_gpu(warmup.data(), warmup.size() / 2, rate, 2, true);
        warmup.clear();
        warmup.shrink_to_fit();
        for (int channels : {1, 2}) for (bool floats : {false, true}) {
            for (double seconds : {0.02, 0.1, 0.25, 0.5, 0.625, 0.75, 1.0, 1.125, 1.25, 1.5, 2.0, 2.25, 2.5, 3.0, 5.0, 10.0, 60.0}) {
                size_t frames = size_t(seconds * rate) + 7;
                std::vector<int16_t> pcm(frames * channels);
                std::vector<float> fp32(frames * channels);
                uint32_t seed = 17;
                for (size_t i = 0; i < pcm.size(); ++i) {
                    seed = 1664525 * seed + 1013904223;
                    pcm[i] = int16_t(seed >> 16);
                    fp32[i] = pcm[i] / 26214.0f;
                }
                const void* input = floats ? static_cast<const void*>(fp32.data()) : pcm.data();
                auto expected = resample_to_16k_cpu(input, frames, rate, channels, floats);
                std::vector<double> times[3];
                int rounds = seconds <= 3 ? 101 : seconds <= 10 ? 31 : 11;
                for (int run = -1; run < rounds; ++run) for (int order = 0; order < 3; ++order) {
                    int mode = (order + run + 3) % 3;
                    auto start = Clock::now();
                    auto out = mode == 0 ? resample_to_16k_cpu(input, frames, rate, channels, floats)
                             : mode == 1 ? resample_to_16k_gpu(input, frames, rate, channels, floats)
                                         : resample_to_16k(input, frames, rate, channels, floats);
                    double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                    if (out.size() != expected.size() || memcmp(out.data(), expected.data(), out.size() * sizeof(float))) {
                        fprintf(stderr, "Mismatch: rate=%d channels=%d float=%d frames=%zu mode=%d\n", rate, channels, floats, frames, mode);
                        return 1;
                    }
                    if (run >= 0) times[mode].push_back(us);
                }
                printf("{\"rate\":%d,\"channels\":%d,\"float32\":%s,\"seconds\":%.3f,\"cpu_us\":%.3f,\"gpu_us\":%.3f,\"auto_us\":%.3f,\"selected\":\"%s\"}\n",
                       rate, channels, floats ? "true" : "false", seconds,
                       median(times[0]), median(times[1]), median(times[2]),
                       frames < audio_gpu_min_frames(rate, channels, floats) ? "cpu" : "gpu");
                fflush(stdout);
            }
        }
    }
}
