// Test-only ABI interposer for NVIDIA NeMo-Speech.cpp v0.3.1.
// CUDA reference fixtures contain the exact cache input and outputs for each selected call.
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemo_speech::asr {
class SortformerModel {
public:
    struct ChunkOutput {
        std::vector<float> preds;
        int total_frames;
        std::vector<float> chunk_embs;
        int chunk_frames;
        std::vector<float> native_preds;
        int native_total_frames;
    };
    ChunkOutput run_chunk(const float*, int, const float*, int, const float*, int);
};

SortformerModel::ChunkOutput SortformerModel::run_chunk(const float* mel, int n,
        const float* cache, int nc, const float* fifo, int nf) {
    using Run = ChunkOutput (*)(SortformerModel*, const float*, int, const float*, int, const float*, int);
    static auto run = reinterpret_cast<Run>(dlsym(RTLD_NEXT,
        "_ZN11nemo_speech3asr15SortformerModel9run_chunkEPKfiS3_iS3_i"));
    if (!run) throw std::runtime_error("NeMo-Speech.cpp v0.3.1 run_chunk not found");
    auto result = run(this, mel, n, cache, nc, fifo, nf);
    static int index = 0;
    const int window = index++;
    const char* dir = std::getenv("SORTFORMER_FIXTURE_DIR");
    // First, first compression/steady, and last windows for the 87-minute benchmark.
    // Always retain window zero for shorter reference clips.
    if (!dir || (window > 2 && window != 247)) return result;
    std::ofstream out(std::string(dir) + "/window-" + std::to_string(window) + ".bin", std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    const int32_t header[] = {n, nc + nf, result.chunk_frames, result.native_total_frames};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    auto write = [&](const float* x, size_t count) {
        if (count) out.write(reinterpret_cast<const char*>(x), std::streamsize(count * sizeof(float)));
    };
    write(mel, size_t(n) * 128);
    write(cache, size_t(nc) * 512);
    write(fifo, size_t(nf) * 512);
    write(result.chunk_embs.data(), result.chunk_embs.size());
    write(result.native_preds.data(), result.native_preds.size());
    return result;
}
} // namespace nemo_speech::asr
