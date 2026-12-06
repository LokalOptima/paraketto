// Test-only interposition on the pinned SDK's own v3-offline window boundary.
#include "diarization/speaker_cache.h"
#include "common.h"
#include "sortformer_model.h"
#include <dlfcn.h>
#include <cstdio>

namespace nemo_speech::asr {
SortformerModel::ChunkOutput SortformerModel::run_chunk(const float* mel, int n,
        const float* cache_input, int cached, const float* fifo, int fifo_rows) {
    using Run = ChunkOutput(*)(SortformerModel*,const float*,int,const float*,int,const float*,int);
    static auto run = reinterpret_cast<Run>(dlsym(RTLD_NEXT,
        "_ZN11nemo_speech3asr15SortformerModel9run_chunkEPKfiS3_iS3_i"));
    if (!run || fifo_rows) throw std::runtime_error("expected v0.3.1 offline Sortformer");
    using namespace paraketto::diarization;
    const auto& sc = cfg().scoring;
    static SpeakerCache replay({sc.sil_frames_per_spk,sc.pred_score_threshold,sc.scores_boost_latest,
                                sc.strong_boost_rate,sc.weak_boost_rate,sc.min_pos_scores_rate});
    static unsigned index = 0;
    if (!cached) { replay.reset(); index = 0; }
    if (replay.frames()!=cached) throw std::runtime_error("replayed cache length differs");
    if (cached) {
        std::vector<float> actual(cached*512);
        CUDA_CHECK(cudaMemcpy(actual.data(),replay.embeddings(),actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
        if (!std::equal(actual.begin(),actual.end(),cache_input))
            throw std::runtime_error("GPU replay cache differs at SDK window "+std::to_string(index));
    }
    auto output = run(this,mel,n,cache_input,cached,fifo,fifo_rows);
    struct Device {
        float* data = nullptr;
        explicit Device(const std::vector<float>& values) {
            CUDA_CHECK(cudaMalloc(&data,values.size()*sizeof(float)));
            CUDA_CHECK(cudaMemcpy(data,values.data(),values.size()*sizeof(float),cudaMemcpyHostToDevice));
        }
        ~Device() {cudaFree(data);}
    } embeddings(output.chunk_embs), native(output.native_preds), silence(learnable_silence_embedding());
    const int left = index ? 1 : 0;
    // The following SDK window validates this state only when a full chunk was emitted.
    const int right = n > (264+left)*8 ? 1 : 0;
    replay.update(embeddings.data,native.data,silence.data,output.chunk_frames,left,right,nullptr);
    std::fprintf(stderr,"verified input cache for SDK window %u\n",index++);
    return output;
}
}
