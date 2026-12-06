#include "frontend.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <future>
#include <stdexcept>
#include <vector>

// Standalone benchmark adapter for the pinned v0.3.1 16 kHz, 128-bin diarizer.
class MelSpectrogramExtractor;
using Output = std::vector<float>;
using Produce = int (*)(MelSpectrogramExtractor&, const Output&, size_t, int64_t, Output&);
using Compute = void (*)(MelSpectrogramExtractor*, const float*, size_t, Output&, int&, bool, bool);

static std::atomic<int> threads_requested{1};
static std::atomic<bool> validate_once{true};
void diar_frontend_workers(int count) { threads_requested = count; }
template<class T> T lookup(const char* name) {
    auto symbol = reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
    if (!symbol) throw std::runtime_error(name);
    return symbol;
}

namespace {
constexpr int hop = 160, half = 256, bins = 128;
int64_t available_frames(int64_t end) {
    return end < half ? 0 : (end - half) / hop + 1;
}

// Frame centers are absolute in the recording. Keep the SDK's left boundary
// behavior and give every worker the samples on both sides of its FFT windows.
Output compute_frames(MelSpectrogramExtractor& fe, const float* audio, int64_t base,
                      int64_t end, int64_t first, int64_t limit, int workers) {
    static const auto compute = lookup<Compute>("_ZNK23MelSpectrogramExtractor7computeEPKfmRSt6vectorIfSaIfEERibb");
    int64_t count = limit - first;
    Output out(count * bins);
    auto job = [&](int worker) {
        int64_t begin_frame = first + count * worker / workers;
        int64_t end_frame = first + count * (worker + 1) / workers;
        bool at_start = begin_frame * hop < half;
        int64_t sample_begin = at_start ? 0 : begin_frame * hop - half;
        int64_t sample_end = (end_frame - 1) * hop + half;
        if (sample_begin < base || sample_end > end)
            throw std::runtime_error("unavailable samples");
        Output features;
        int n = 0;
        compute(&fe, audio + (sample_begin - base), sample_end - sample_begin,
                features, n, at_start, false);
        int64_t skip = at_start ? begin_frame : 0;
        if (skip + end_frame - begin_frame > n) throw std::runtime_error("short features");
        std::copy_n(features.data() + skip * bins, (end_frame - begin_frame) * bins,
                    out.data() + (begin_frame - first) * bins);
    };
    std::vector<std::future<void>> tasks;
    for (int i = 1; i < workers; ++i) tasks.push_back(std::async(std::launch::async, job, i));
    job(0);
    for (auto& task : tasks) task.get();
    return out;
}

struct Ahead {
    const float* pcm = nullptr;
    size_t samples = 0, block = 0;
    bool verify = false;
    int64_t first = 0, limit = 0;
    std::future<Output> features;
};
thread_local Ahead ahead;
}

DiarFrontendLookahead::DiarFrontendLookahead(const float* pcm, size_t samples, size_t block, bool verify) {
    ahead.pcm = pcm;
    ahead.samples = samples;
    ahead.block = block;
    ahead.verify = verify;
}
DiarFrontendLookahead::~DiarFrontendLookahead() {
    // Releasing an async future joins the worker before the SDK extractor dies.
    ahead = {};
}

int produce_new_mel_frames(MelSpectrogramExtractor& fe, const Output& audio,
                           size_t audio_base, int64_t first, Output& out) {
    static const auto original = lookup<Produce>("_Z22produce_new_mel_framesR23MelSpectrogramExtractorRKSt6vectorIfSaIfEEmlRS3_");
    int64_t end = audio_base + audio.size();
    int64_t limit = available_frames(end);
    int64_t count = limit - first;
    int workers = threads_requested.load();
    int result;
    bool verify = false;
    if (ahead.features.valid()) {
        if (first != ahead.first || limit != ahead.limit)
            throw std::runtime_error("unexpected SDK lookahead frame range");
        out = ahead.features.get();
        result = count;
        verify = ahead.verify;
    } else if (workers == 1 || count < 4096) {
        result = original(fe, audio, audio_base, first, out);
    } else {
        out = compute_frames(fe, audio.data(), audio_base, end, first, limit, workers);
        result = count;
        verify = validate_once.exchange(false) || ahead.verify;
    }
    if (verify) {
        Output expected;
        if (original(fe, audio, audio_base, first, expected) != result || expected.size() != out.size() ||
            std::memcmp(expected.data(), out.data(), out.size() * sizeof(float)) != 0)
            throw std::runtime_error("raw features differ from reference");
    }
    if (ahead.pcm && end < static_cast<int64_t>(ahead.samples)) {
        int64_t next_end = std::min(ahead.samples, size_t(end) + ahead.block);
        int64_t next_limit = available_frames(next_end);
        if (next_limit > limit) {
            ahead.first = limit;
            ahead.limit = next_limit;
            ahead.features = std::async(std::launch::async,
                [&fe, pcm = ahead.pcm, next_end, limit, next_limit] {
                    return compute_frames(fe, pcm, 0, next_end, limit, next_limit, 1);
                });
        }
    }
    return result;
}
