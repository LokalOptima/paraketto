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

int produce_new_mel_frames(MelSpectrogramExtractor& fe, const Output& audio,
                           size_t audio_base, int64_t first, Output& out) {
    static const auto original=lookup<Produce>("_Z22produce_new_mel_framesR23MelSpectrogramExtractorRKSt6vectorIfSaIfEEmlRS3_");
    static const auto compute=lookup<Compute>("_ZNK23MelSpectrogramExtractor7computeEPKfmRSt6vectorIfSaIfEERibb");
    constexpr int hop=160, half=256, bins=128;
    const int64_t end=audio_base+audio.size();
    const int64_t limit=end<half?0:((end-half)/hop+1);
    const int64_t count=limit-first;
    const int workers=threads_requested.load();
    int result;
    if (workers==1 || count<4096) {
        result=original(fe,audio,audio_base,first,out);
    } else {
        out.resize(count*bins);
        auto job=[&](int worker){
            const int64_t begin_frame=first+count*worker/workers;
            const int64_t end_frame=first+count*(worker+1)/workers;
            const bool at_start=begin_frame*hop < half;
            const int64_t sample_begin=at_start?0:begin_frame*hop-half;
            const int64_t sample_end=(end_frame-1)*hop+half;
            if (sample_begin<static_cast<int64_t>(audio_base) || sample_end>end)
                throw std::runtime_error("unavailable samples");
            Output features;
            int n=0;
            compute(&fe,audio.data()+(sample_begin-audio_base),sample_end-sample_begin,
                    features,n,at_start,false);
            const int64_t skip=at_start?begin_frame:0;
            if (skip+end_frame-begin_frame>n) throw std::runtime_error("short features");
            std::copy_n(features.data()+skip*bins,(end_frame-begin_frame)*bins,
                        out.data()+(begin_frame-first)*bins);
        };
        std::vector<std::future<void>> tasks;
        for(int i=1;i<workers;++i) tasks.push_back(std::async(std::launch::async,job,i));
        job(0);
        for(auto& task:tasks) task.get();
        result=count;
        if(validate_once.exchange(false)){
            Output expected;
            const int n=original(fe,audio,audio_base,first,expected);
            if(n!=result || expected.size()!=out.size() ||
               std::memcmp(expected.data(),out.data(),out.size()*sizeof(float))!=0)
                throw std::runtime_error("raw features differ from reference");
        }
    }
    return result;
}
