#include "diarization.h"
#include "frontend.h"
#include "sortformer_window.h"
#include "speaker_cache.h"
#include "common.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace paraketto {
namespace {
constexpr int stride = 8, speakers = 8, chunk = 264;
constexpr int max_mel = (chunk+2)*stride;
constexpr int max_pcm = max_mel*160+512;
struct Workspace {
    float pcm[max_pcm], mel[max_mel*128];
    float embeddings[(chunk+2)*512];
    float native[(2*chunk+2)*stride*speakers];
    uint16_t flags[chunk*stride];
};

__global__ void threshold(const float* probabilities, int frames, uint16_t* flags) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= frames) return;
    uint16_t bits = 0;
    for (int s=0; s<speakers; ++s) {
        float p = probabilities[row*speakers+s];
        if (p > 0.641f) bits |= 1u << s;
        if (p < 0.561f) bits |= 1u << (speakers+s);
    }
    flags[row] = bits;
}

// Match the reference order of hysteresis, padding, gap merging and duration
// filtering. Keep interval comparisons on its seconds clock before rounding.
std::vector<SpeakerTurn> extract_turns(const uint16_t* flags, int frames, int samples) {
    constexpr double frame_seconds = double(0.01f); // checkpoint stores its stride in FP32
    std::vector<SpeakerTurn> turns;
    for (int s=0; s<speakers; ++s) {
        int start = -1;
        double merged_start = 0, merged_end = -1;
        auto publish = [&] {
            if (merged_end - merged_start >= 0.511) {
                int64_t a = std::min<int64_t>(samples,std::llround(merged_start*16000.0));
                int64_t b = std::min<int64_t>(samples,std::llround(merged_end*16000.0));
                if (b>a) turns.push_back({s+1,a,b});
            }
        };
        for (int i=0; i<=frames; ++i) {
            if (start < 0) {
                if (i<frames && (flags[i] & (1u<<s))) start = i;
                continue;
            }
            if (i<frames && !(flags[i] & (1u<<(speakers+s)))) continue;
            double a = std::max(0.0,start*frame_seconds-0.229);
            double b = std::min(frames*frame_seconds,i*frame_seconds+0.079);
            if (merged_end >= 0 && a-merged_end < 0.296) merged_end = std::max(merged_end,b);
            else {
                publish();
                merged_start = a;
                merged_end = b;
            }
            start = -1;
        }
        publish();
    }
    std::sort(turns.begin(),turns.end(),[](const auto& a, const auto& b) {return a.start_sample < b.start_sample;});
    return turns;
}
}

struct Diarizer::Impl {
    diarization::SortformerWindow model;
    diarization::Frontend frontend;
    diarization::SpeakerCache cache;
    cudaStream_t stream = nullptr;
    Workspace* w = nullptr;
    DiarizationOptions options;
    cudaGraphExec_t graphs[2]{};
    const float* graph_input[2]{};
    std::vector<cudaEvent_t> windows;
    uint16_t* timeline = nullptr;
    int timeline_capacity = 0;
    int device = 0;
    Impl(const std::string& path, DiarizationOptions opt)
        : model(path, opt.precision == DiarizationPrecision::q8 ?
                diarization::SortformerProjection::q8 : diarization::SortformerProjection::cutlass_fp16),
          cache(model.scoring()), options(opt) {}
    void init() {
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(frontend.init(model.mel_filterbank()));
        int regular, high;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&regular,&high));
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream,cudaStreamNonBlocking,options.high_priority ? high : regular));
        model.reserve(max_mel,chunk);
        CUDA_CHECK(cudaMalloc(&w,sizeof(Workspace)));
    }
    void prepare(int frames) {
        if (frames > timeline_capacity) {
            uint16_t* next = nullptr;
            CUDA_CHECK(cudaMallocHost(&next,size_t(frames)*sizeof(*next)));
            if (timeline) cudaFreeHost(timeline);
            timeline = next;
            timeline_capacity = frames;
        }
        unsigned count = (frames+chunk*stride-1)/(chunk*stride);
        size_t depth = std::min(options.max_in_flight_windows,count);
        while (windows.size() < depth) {
            windows.push_back(nullptr);
            auto status = cudaEventCreateWithFlags(&windows.back(),cudaEventDisableTiming);
            if (status != cudaSuccess) { windows.pop_back(); CUDA_CHECK(status); }
        }
    }
    void encode(int mel_frames) {
        const float* state = cache.embeddings();
        auto launch = [&] {
            model.forward(w->mel,mel_frames,state,cache.frames(),w->embeddings,w->native,stream);
        };
        if (!options.use_window_graphs || cache.frames() != chunk || mel_frames != max_mel) {
            launch();
            return;
        }
        // Both cache buffers have stable addresses. Partial windows run with
        // their exact shapes. Across recordings only these two graphs persist.
        int slot = graph_input[0] && graph_input[0] != state ? 1 : 0;
        if (!graphs[slot]) {
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            try { launch(); }
            catch (...) {
                cudaStreamEndCapture(stream,&graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
            auto status = cudaGraphInstantiate(&graphs[slot],graph,0);
            cudaGraphDestroy(graph);
            CUDA_CHECK(status);
            graph_input[slot] = state;
        }
        CUDA_CHECK(cudaGraphLaunch(graphs[slot],stream));
    }
    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto graph : graphs) if (graph) cudaGraphExecDestroy(graph);
        for (auto event : windows) if (event) cudaEventDestroy(event);
        if (timeline) cudaFreeHost(timeline);
        if (w) cudaFree(w);
        if (stream) cudaStreamDestroy(stream);
    }
};

Diarizer::Diarizer(const std::string& path, DiarizationOptions options) : impl_(std::make_unique<Impl>(path,options)) { impl_->init(); }
Diarizer::~Diarizer() = default;

std::vector<SpeakerTurn> Diarizer::diarize(const float* pcm, int samples) {
    if (samples < 0 || (samples && !pcm)) throw std::invalid_argument("invalid diarization PCM range");
    if (!samples) return {};
    auto& x = *impl_;
    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));
    if (current_device != x.device) throw Error("diarizer used on a different CUDA device");
    x.cache.reset();
    int frames = samples/160 + 1;
    x.prepare(frames);
    // A failed launch can leave earlier copies using the caller's PCM.
    struct Pending {
        cudaStream_t stream;
        ~Pending() { if (stream) cudaStreamSynchronize(stream); }
    } pending{x.stream};
    unsigned index = 0;
    for (int start=0; start<frames; start+=chunk*stride) {
        cudaEvent_t event = x.windows.empty() ? nullptr : x.windows[index % x.windows.size()];
        if (event && index >= x.windows.size()) CUDA_CHECK(cudaEventSynchronize(event));
        int emitted = std::min(chunk*stride,frames-start);
        int left = std::min(stride,start);
        int right = std::min(stride,frames-start-emitted);
        int mel_frames = left + emitted + right;
        int64_t first_center = int64_t(start-left)*160;
        int64_t input_start = std::max<int64_t>(0,first_center-256);
        int64_t input_end = std::min<int64_t>(samples,first_center+int64_t(mel_frames-1)*160+256);
        int count = int(input_end-input_start);
        auto* w = x.w;
        CUDA_CHECK(cudaMemcpyAsync(w->pcm,pcm+input_start,count*sizeof(float),cudaMemcpyHostToDevice,x.stream));
        CUDA_CHECK(x.frontend.compute(w->pcm,count,first_center-input_start,mel_frames,w->mel,x.stream));
        int cached = x.cache.frames();
        x.encode(mel_frames);
        int window_frames = (mel_frames+stride-1)/stride;
        int lc = left/stride, rc = (right+stride-1)/stride;
        x.cache.update(w->embeddings,w->native,x.model.learned_silence(),window_frames,lc,rc,x.stream);
        const float* probs = w->native + (cached+lc)*stride*speakers;
        threshold<<<(emitted+127)/128,128,0,x.stream>>>(probs,emitted,w->flags);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(x.timeline+start,w->flags,emitted*sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost,x.stream));
        if (event) CUDA_CHECK(cudaEventRecord(event,x.stream));
        ++index;
    }
    CUDA_CHECK(cudaStreamSynchronize(x.stream));
    pending.stream = nullptr;
    return extract_turns(x.timeline,frames,samples);
}
}
