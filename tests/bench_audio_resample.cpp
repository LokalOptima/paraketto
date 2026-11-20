// Comparison tool invoked by bench_audio_resample.py after WAV validation.
// Both paths must produce identical normalized PCM samples on every run.
#include "audio_resample.h"
#include "common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
    if (argc != 5) return 1;
    int rate = std::stoi(argv[4]);
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) return 1;
    auto* data = static_cast<char*>(mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0));
    if (data == MAP_FAILED) return 1;
    size_t offset = std::stoull(argv[2]), frames = std::stoull(argv[3]);
    if (offset > size_t(st.st_size) || frames > (size_t(st.st_size) - offset) / 4) return 1;
    auto init = Clock::now();
    CUDA_CHECK(cudaFree(0));
    printf("CUDA init %.6f s\n", std::chrono::duration<double>(Clock::now() - init).count());
    std::vector<float> reference;
    for (int i = 0; i < 6; ++i) {
        bool gpu = i % 2;
        auto start = Clock::now();
        auto out = gpu ? paraketto::resample_to_16k_gpu(data + offset, frames, rate, 2, false) : paraketto::resample_to_16k_cpu(data + offset, frames, rate, 2, false);
        double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        printf("%s run %d %.6f s samples %zu\n", gpu ? "GPU" : "CPU", i / 2 + 1, elapsed, out.size());
        fflush(stdout);
        if (i == 0) reference = std::move(out);
        if (gpu) {
            if (out != reference) {
                fprintf(stderr, "GPU output is not byte-identical to FFmpeg reference\n");
                return 1;
            }
            puts("GPU output: every sample matches the CPU reference exactly");
        }
    }
    munmap(data, st.st_size);
    close(fd);
}
