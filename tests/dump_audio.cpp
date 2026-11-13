// Test/benchmark helper: normalize a WAV with the production loader and write
// raw int16 samples so Python can compare exact bytes with the FFmpeg command.
#include "wav.h"
#include <chrono>
#include <cmath>
#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    try {
        auto start = std::chrono::steady_clock::now();
        auto wav = paraketto::read_wav(argv[1]);
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        FILE* output = fopen(argv[2], "wb");
        if (!output) return 1;
        int16_t block[65536];
        for (size_t pos = 0; pos < wav.samples.size(); pos += 65536) {
            size_t count = std::min(size_t(65536), wav.samples.size() - pos);
            for (size_t i = 0; i < count; ++i) block[i] = int16_t(lrintf(wav.samples[pos + i] * 32768.0f));
            if (fwrite(block, sizeof(int16_t), count, output) != count) { fclose(output); return 1; }
        }
        if (fclose(output)) return 1;
        printf("{\"samples\":%zu,\"load_convert_seconds\":%.9f}\n", wav.samples.size(), seconds);
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
