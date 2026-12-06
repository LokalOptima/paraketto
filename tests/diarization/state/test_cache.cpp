#include "diarization/speaker_cache.h"
#include "aosc_state.h"
#include "common.h"
#include <iostream>
#include <random>
#include <vector>

using namespace paraketto;
using namespace paraketto::diarization;
namespace ref = nemo_speech::asr;

struct DeviceInput {
    float* data = nullptr;
    explicit DeviceInput(const std::vector<float>& values) {
        CUDA_CHECK(cudaMalloc(&data,values.size()*sizeof(float)));
        CUDA_CHECK(cudaMemcpy(data,values.data(),values.size()*sizeof(float),cudaMemcpyHostToDevice));
    }
    ~DeviceInput() { cudaFree(data); }
};

int main() {
    try {
        std::mt19937 rng(541);
        std::uniform_real_distribution<float> sample(0,1);
        std::vector<float> silence(512);
        for (auto& f : silence) f = -sample(rng);
        DeviceInput gpu_silence(silence);
        CacheScoring scoring;
        scoring.silence_rows_per_speaker = 1;
        ref::DiarScoringConfig cpu_scoring;
        cpu_scoring.sil_frames_per_spk = scoring.silence_rows_per_speaker;
        SpeakerCache gpu(scoring);
        for (int pattern=0; pattern<3; ++pattern) {
            ref::AoscState cpu(ref::DiarGeometry::v3_offline(),cpu_scoring,8,512,silence);
            gpu.reset();
            for (int step=0; step<8; ++step) {
                int left = step > 0;
                int right = step < 7;
                int emitted = step == 7 ? 17 : 264;
                int window = left + emitted + right;
                int total = window + gpu.frames();
                std::vector<float> emb(window*512), native(total*8*8), coarse(total*8);
                for (auto& f : emb) f = sample(rng);
                for (int f=0; f<total; ++f)
                    for (int u=0; u<8; ++u)
                        for (int s=0; s<8; ++s) {
                            float p = 0.f;
                            if (pattern==1) p = (f % 8 == s) ? 0.875f : 0.125f;
                            if (pattern==2) p = (f % 8 == s) ? 0.6f+0.4f*sample(rng) : sample(rng)*0.14f;
                            native[(f*8+u)*8+s] = p;
                            coarse[f*8+s] += p;
                        }
                for (auto& f : coarse) f *= 0.125f;
                DeviceInput gpu_emb(emb), gpu_native(native);
                gpu.update(gpu_emb.data,gpu_native.data,gpu_silence.data,window,left,right,nullptr);
                cpu.update(emb.data(),window,coarse.data(),left,right);
                if (gpu.frames()!=cpu.spkcache_frames()) throw std::runtime_error("cache length differs");
                std::vector<float> cache(cpu.spkcache().size());
                CUDA_CHECK(cudaMemcpy(cache.data(),gpu.embeddings(),cache.size()*sizeof(float),cudaMemcpyDeviceToHost));
                if (cache!=cpu.spkcache()) throw std::runtime_error("cache selection differs at pattern " +
                    std::to_string(pattern) + " window " + std::to_string(step));
            }
        }
        std::cout << "24 complete GPU cache states matched the pinned SDK CPU algorithm\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
