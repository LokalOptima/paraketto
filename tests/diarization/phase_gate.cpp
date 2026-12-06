#include "phase_gate.h"
#include <chrono>
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#include <nvtx3/nvToolsExt.h>
#include <condition_variable>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
std::mutex mutex;
std::condition_variable changed;
bool in_window=false;
int allowed=0;
int decoder_limit = -1, decoder_starts = 0;
Phase current=other;
PhaseStats stats;
auto since=Clock::now();
bool may_run() {return current==drained || !allowed || (allowed & bit(current));}
double seconds(Clock::duration d) {return std::chrono::duration<double>(d).count();}
bool recording = false;
std::vector<WindowTiming> windows;
unsigned capture_first = 0, capture_last = 0;
cudaError_t capture_status = cudaSuccess;
double phase_elapsed(Phase p, Clock::time_point now) {
    return stats.seconds[p] + (current == p ? seconds(now - since) : 0.0);
}
struct Permit {
    Permit() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [] {
            return may_run() && (current != dec || decoder_limit < 0 || decoder_starts < decoder_limit);
        });
        if (in_window) throw std::logic_error("benchmark expects one diarizer");
        in_window=true;
        ++stats.starts[current];
        if (current == dec) ++decoder_starts;
        if (recording) {
            unsigned index = windows.size() + 1;
            if (index == capture_first) capture_status = cudaProfilerStart();
            if (index >= capture_first && index <= capture_last) nvtxRangePushA("Sortformer window");
            auto now = Clock::now();
            windows.push_back({now, {}, phase_elapsed(enc, now), phase_elapsed(dec, now)});
        }
    }
    ~Permit() {
        std::lock_guard lock(mutex);
        if (recording) {
            auto& w = windows.back();
            w.end = Clock::now();
            w.encoder_s = phase_elapsed(enc, w.end) - w.encoder_s;
            w.decoder_s = phase_elapsed(dec, w.end) - w.decoder_s;
            unsigned index = windows.size();
            if (index >= capture_first && index <= capture_last) nvtxRangePop();
            if (index == capture_last && capture_status == cudaSuccess)
                capture_status = cudaProfilerStop();
        }
        in_window=false;
        changed.notify_all();
    }
};
}
void record_windows(unsigned count, unsigned first, unsigned length) {
    if (length && (!first || first > count || length > count - first + 1))
        throw std::invalid_argument("capture range outside meeting");
    capture_status = cudaSuccess;
    windows.clear();
    windows.reserve(count);
    capture_first = first;
    capture_last = length ? first + length - 1 : 0;
    recording = true;
}
std::vector<WindowTiming> take_window_timings() {
    recording = false;
    if (capture_status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(capture_status));
    return std::move(windows);
}
extern "C" void phase_reset(int mask) {
    std::lock_guard lock(mutex);
    if(in_window) throw std::logic_error("previous window still running");
    decoder_limit = -1;
    decoder_starts = 0;
    allowed=mask; current=other; stats={}; since=Clock::now();
}
void limit_decoder_windows(int count) {
    std::lock_guard lock(mutex);
    decoder_limit = count;
}
extern "C" void phase_set(Phase next) {
    std::unique_lock lock(mutex);
    auto now=Clock::now();
    stats.seconds[current]+=seconds(now-since);
    if (next == dec && current != dec) decoder_starts = 0;
    current=next;
    if(in_window && !(allowed & allow_window_to_finish) && !may_run()){
        changed.wait(lock,[]{return !in_window;});
        stats.boundary_wait_s+=seconds(Clock::now()-now);
    }
    since=Clock::now();
    changed.notify_all();
}
extern "C" PhaseStats phase_stats() {
    std::lock_guard lock(mutex);
    return stats;
}
namespace nemo_speech::asr {
class SortformerModel {
public:
    struct ChunkOutput {
        std::vector<float> preds;
        int total_frames=0;
        std::vector<float> chunk_embs;
        int chunk_frames=0;
        std::vector<float> native_preds;
        int native_total_frames=0;
    };
    ChunkOutput run_chunk(const float*,int,const float*,int,const float*,int);
};
SortformerModel::ChunkOutput SortformerModel::run_chunk(const float* mel_data,int n,
    const float* cache,int nc,const float* fifo,int nf) {
    using Call=ChunkOutput(*)(SortformerModel*,const float*,int,const float*,int,const float*,int);
    static auto run=reinterpret_cast<Call>(dlsym(RTLD_NEXT,
        "_ZN11nemo_speech3asr15SortformerModel9run_chunkEPKfiS3_iS3_i"));
    if (!run) throw std::runtime_error("missing v0.3.1 model function");
    Permit permit;
    return run(this,mel_data,n,cache,nc,fifo,nf);
}
}
