#include "phase_gate.h"
#include <chrono>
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
Phase current=other;
PhaseStats stats;
auto since=Clock::now();
bool may_run() {return current==drained || !allowed || (allowed & bit(current));}
double seconds(Clock::duration d) {return std::chrono::duration<double>(d).count();}
struct Permit {
    Permit() {
        std::unique_lock lock(mutex);
        changed.wait(lock,may_run);
        if (in_window) throw std::logic_error("benchmark expects one diarizer");
        in_window=true;
        ++stats.starts[current];
    }
    ~Permit() {
        std::lock_guard lock(mutex);
        in_window=false;
        changed.notify_all();
    }
};
}
extern "C" void phase_reset(int mask) {
    std::lock_guard lock(mutex);
    if(in_window) throw std::logic_error("previous window still running");
    allowed=mask; current=other; stats={}; since=Clock::now();
}
extern "C" void phase_set(Phase next) {
    std::unique_lock lock(mutex);
    auto now=Clock::now();
    stats.seconds[current]+=seconds(now-since);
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
