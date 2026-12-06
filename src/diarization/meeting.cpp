#include "diarization.h"
#include "paraketto.h"
#include <future>

namespace paraketto {
DiarizedTranscript transcribe_meeting(Pipeline& asr, Diarizer& diarizer, const float* pcm,
                                      int samples, std::function<void(int,int)> progress,
                                      MeetingOptions options, MeetingTimings* timings) {
    if (samples < 0 || (samples && !pcm)) throw Error("invalid meeting PCM range");
    if (options.decoder_batch_width < 1 || options.decoder_batch_width > 64)
        throw Error("meeting decoder batch width must be 1 through 64");
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    struct Restore {
        Pipeline& asr;
        int width;
        bool ahead, graph, reuse;
        cudaStream_t regular, high = nullptr;
        ~Restore() {
            asr.batch.width = width;
            asr.prepare_next_chunk = ahead;
            asr.cuda_model.use_step_graph = graph;
            asr.cuda_model.reuse_prediction_after_blank = reuse;
            asr.stream = asr.cuda_model.stream = regular;
            if (high) cudaStreamDestroy(high);
        }
    } restore{asr,asr.batch.width,asr.prepare_next_chunk,asr.cuda_model.use_step_graph,
              asr.cuda_model.reuse_prediction_after_blank,asr.stream};

    if (options.prioritize_asr) {
        int regular, high;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&regular,&high));
        CUDA_CHECK(cudaStreamCreateWithPriority(&restore.high,cudaStreamDefault,high));
        asr.stream = asr.cuda_model.stream = restore.high;
    }
    asr.batch.width = options.decoder_batch_width;
    asr.prepare_next_chunk = options.prepare_next_chunk;
    asr.cuda_model.use_step_graph = true;
    asr.cuda_model.reuse_prediction_after_blank = true;

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto elapsed = [](auto a, auto b) { return std::chrono::duration<double>(b-a).count(); };
    double speakers_ready = 0;
    auto speaker_work = std::async(std::launch::async,[&] {
        CUDA_CHECK(cudaSetDevice(device));
        auto turns = diarizer.diarize(pcm,samples);
        speakers_ready = elapsed(start,Clock::now());
        return turns;
    });
    DiarizedTranscript result;
    result.text = asr.transcribe(pcm,samples,std::move(progress),true);
    double asr_ready = elapsed(start,Clock::now());
    result.turns = speaker_work.get();
    const auto join_start = Clock::now();
    result.words = assign_speakers(asr.last_timestamps,result.turns);
    if (timings) *timings = {asr_ready,speakers_ready,elapsed(join_start,Clock::now())};
    return result;
}
}
