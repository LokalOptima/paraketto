#pragma once

#include "timestamps.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace paraketto {
struct Pipeline;

// Model, input and CUDA errors are reported as paraketto::Error (common.h).
// Sample coordinates use the original mono 16 kHz timeline. Speaker IDs start
// at one and are local to the recording. Different speakers' turns may overlap.
struct SpeakerTurn {
    int speaker;
    int64_t start_sample, end_sample;
};

struct SpeakerWord {
    std::string word;
    int64_t start_sample, end_sample;
    std::vector<TimestampSpan> source_spans;
    unsigned speaker_mask; // bit (speaker - 1), zero if no turn covers the word
};

struct DiarizedTranscript {
    std::string text;
    std::vector<SpeakerTurn> turns;
    std::vector<SpeakerWord> words;
    std::string speaker_text() const;
    std::string json() const;
    std::string json(const std::string& file) const;
};

enum class DiarizationPrecision { q8, fp16 };
struct DiarizationOptions {
    DiarizationPrecision precision = DiarizationPrecision::fp16;
    bool use_window_graphs = true;
    bool high_priority = true;
    // Zero lets the CPU enqueue all windows. A positive limit waits on GPU
    // events to bound queued work without reading intermediate speaker state.
    unsigned max_in_flight_windows = 2;
};
struct MeetingTimings {
    double asr_ready_seconds = 0, speakers_ready_seconds = 0, join_seconds = 0;
};
struct MeetingOptions {
    int decoder_batch_width = 52;
    bool prepare_next_chunk = true;
    bool prioritize_asr = false;
};

class Diarizer {
public:
    explicit Diarizer(const std::string& gguf_path, DiarizationOptions options = {});
    ~Diarizer();
    Diarizer(const Diarizer&) = delete;
    Diarizer& operator=(const Diarizer&) = delete;
    // Reuse a model sequentially across recordings. A call starts a fresh
    // speaker timeline. Use separate instances for concurrent diarizations.
    std::vector<SpeakerTurn> diarize(const float* pcm, int sample_count);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<SpeakerWord> assign_speakers(const TimestampDiagnostics& timing,
                                         const std::vector<SpeakerTurn>& turns);

DiarizedTranscript transcribe_meeting(Pipeline& asr, Diarizer& diarizer, const float* pcm,
                                      int sample_count, std::function<void(int,int)> progress = {},
                                      MeetingOptions options = {}, MeetingTimings* timings = nullptr);
}
