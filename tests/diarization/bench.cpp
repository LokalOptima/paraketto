#include "paraketto.h"
#include <nemo_speech/diar.h>
#include <chrono>
#include "phase_gate.h"
#include <memory>
#include <fstream>
#include <array>
#include <cmath>

#include <future>

#include <iostream>

#include <stdexcept>

#include <tuple>

using Clock = std::chrono::steady_clock;
using Turn = std::tuple<int,double,double>;
static void check(nemo_speech_asr_status s) {
    if (s != 0) throw std::runtime_error(nemo_speech_asr_last_error());
}
using Span = paraketto::TimestampSpan;
static std::vector<unsigned> label_words(const paraketto::TimestampDiagnostics& timing,
                                         const std::vector<Turn>& turns) {
    std::array<std::vector<Span>,8> by_speaker;
    for (const auto& [id, a, b] : turns) {
        auto& intervals = by_speaker.at(id-1);
        Span span{std::llround(a*16000.0),std::llround(b*16000.0)};
        if (!intervals.empty() && intervals.back().end_sample >= span.start_sample)
            intervals.back().end_sample=std::max(intervals.back().end_sample,span.end_sample);
        else intervals.push_back(span);
    }
    std::vector<unsigned> masks;
    for (const auto& word: timing.words()) {
        auto spans=timing.source_spans(word.token_begin,word.token_end);
        if(spans.empty()) {
            auto a=timing.source_start(timing.tokens.at(word.token_begin));
            spans.push_back({a,a+1});
        }
        int64_t best=0;
        unsigned mask=0;
        for (unsigned id=0;id<by_speaker.size();++id) {
            const auto& turns=by_speaker[id];
            int64_t score=0;
            for (const auto& span:spans) {
                auto it=std::lower_bound(turns.begin(),turns.end(),span.start_sample,
                    [](const Span& s,int64_t a){return s.end_sample<=a;});
                for (;it!=turns.end() && it->start_sample<span.end_sample;++it)
                    score+=std::min(it->end_sample,span.end_sample)-std::max(it->start_sample,span.start_sample);
            }
            if(score>best) {best=score;mask=0;}
            if(score && score==best) mask|=(1u<<id);
        }
        masks.push_back(mask);
    }
    return masks;
}
struct Mode {
    const char* name;
    bool joint, graph, priority;
    int mask = 0;
};

using Pipeline = paraketto::Pipeline;
static void record_phase(Pipeline::Phase phase) {
    switch (phase) {
    case Pipeline::Phase::preprocessing: phase_set(mel); break;
    case Pipeline::Phase::encoding: phase_set(enc); break;
    case Pipeline::Phase::decoding: phase_set(dec); break;
    case Pipeline::Phase::idle: phase_set(other); break;
    }
}

static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static int benchmark(char** argv, std::string suite) {
    std::vector<Mode> modes;
    if (suite == "matched") {
        modes = {{"graph_asr_priority", false, true, true}, {"graph_free", true, true, false},
                 {"graph_priority", true, true, true}};
    } else if (suite == "phases") {
        modes = {{"asr", false, false, false}, {"free", true, false, false},
                 {"encoder", true, false, false, bit(enc)}, {"decoder", true, false, false, bit(dec)},
                 {"mel_encoder", true, false, false, bit(mel) | bit(enc)},
                 {"high_priority", true, false, true},
                 {"soft_mel_encoder", true, false, false, bit(mel) | bit(enc) | allow_window_to_finish}};
    } else if (suite == "graphs") {
        modes = {{"asr", false, false, false}, {"free", true, false, false},
                 {"graph_asr", false, true, false}, {"graph_free", true, true, false},
                 {"graph_encoder", true, true, false, bit(enc)}, {"graph_decoder", true, true, false, bit(dec)},
                 {"graph_mel_encoder", true, true, false, bit(mel) | bit(enc)},
                 {"graph_priority", true, true, true}};
    } else {
        throw std::invalid_argument("suite must be matched, phases or graphs");
    }
    std::ofstream out(argv[4]);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "round,mode,total_s,asr_s,diar_s,mel_s,enc_s,dec_s,boundary_wait_s,after_asr_s,"
           "windows,mel_starts,enc_starts,dec_starts,drain_starts,turns,asr_same,diar_same,word_labels_same,join_s"
        << std::endl;
    auto wav = paraketto::read_wav(argv[1]);
    Pipeline pipe;
    pipe.init(paraketto::Weights::prefetch(argv[2]));
    pipe.on_phase = record_phase;
    nemo_speech_diar_model_config cfg{};
    cfg.size = sizeof(cfg);
    cfg.model_path = argv[3];
    cfg.preset = "v3-offline";
    cfg.gpu = 0;
    cfg.left_context_frames = -1;
    nemo_speech_diar_model* raw_model = nullptr;
    check(nemo_speech_diar_create(&cfg, &raw_model));
    std::unique_ptr<nemo_speech_diar_model, decltype(&nemo_speech_diar_destroy)>
        model(raw_model, nemo_speech_diar_destroy);

    auto transcribe = [&] {
        // Always release a waiting diarizer window, including on an ASR error.
        std::string text;
        try {
            text = pipe.transcribe(wav.samples.data(), wav.samples.size(), nullptr, true);
        } catch (...) {
            phase_set(drained);
            throw;
        }
        phase_set(drained);
        return std::make_pair(std::move(text), pipe.last_timestamps.json());
    };
    auto diarize = [&] {
        nemo_speech_diar_stream* raw_stream = nullptr;
        check(nemo_speech_diar_stream_open(model.get(), &raw_stream));
        std::unique_ptr<nemo_speech_diar_stream, decltype(&nemo_speech_diar_stream_close)>
            stream(raw_stream, nemo_speech_diar_stream_close);
        check(nemo_speech_diar_stream_push_f32(stream.get(), wav.samples.data(), wav.samples.size(), 16000));
        check(nemo_speech_diar_stream_finish(stream.get()));
        size_t count = 0;
        check(nemo_speech_diar_segments(stream.get(), nullptr, nullptr, 0, &count));
        std::vector<nemo_speech_diar_segment> segments(count);
        check(nemo_speech_diar_segments(stream.get(), nullptr, segments.data(), count, &count));
        std::vector<Turn> turns;
        for (const auto& t : segments) turns.emplace_back(t.speaker, t.start_time, t.end_time);
        return turns;
    };

    phase_reset(0);
    const auto ref_asr = transcribe();
    diar_frontend_workers(1);
    const auto ref_diar = diarize();
    const auto ref_tags = label_words(pipe.last_timestamps, ref_diar);
    pipe.cuda_model.reuse_prediction_after_blank = true;
    if (transcribe() != ref_asr) throw std::runtime_error("predictor reuse changed ASR");
    diar_frontend_workers(8);
    phase_reset(0);
    if (diarize() != ref_diar) throw std::runtime_error("parallel frontend changed turns");
    const unsigned windows = phase_stats().starts[other];
    if (!windows) throw std::runtime_error("no reference windows; check input and SDK version");
    pipe.cuda_model.use_step_graph = true;
    if (transcribe() != ref_asr) throw std::runtime_error("graph warmup changed ASR");

    int least = 0, highest = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &highest));
    cudaStream_t regular = pipe.stream, priority = nullptr;
    CUDA_CHECK(cudaStreamCreateWithPriority(&priority, cudaStreamDefault, highest));
    struct RestoreStream {
        Pipeline& pipe;
        cudaStream_t regular, priority;
        ~RestoreStream() {
            pipe.stream = pipe.cuda_model.stream = regular;
            cudaStreamDestroy(priority);
        }
    } restore{pipe, regular, priority};

    for (int pass = 0; pass < 4; ++pass) {
        for (size_t i = 0; i < modes.size(); ++i) {
            const size_t order = pass % 2 ? modes.size() - i - 1 : i;
            const auto& mode = modes[(order + pass / 2) % modes.size()];
            pipe.cuda_model.use_step_graph = mode.graph;
            pipe.stream = pipe.cuda_model.stream = mode.priority ? priority : regular;
            phase_reset(mode.mask);
            auto start = Clock::now();
            std::future<std::vector<Turn>> worker;
            double diar_s = 0;
            if (mode.joint) worker = std::async(std::launch::async, [&] {
                auto begin = Clock::now();
                auto turns = diarize();
                diar_s = elapsed(begin);
                return turns;
            });
            auto transcript = transcribe();
            double asr_s = elapsed(start);
            auto turns = mode.joint ? worker.get() : std::vector<Turn>{};
            auto join_start = Clock::now();
            auto tags = mode.joint ? label_words(pipe.last_timestamps, turns) : std::vector<unsigned>{};
            double join_s = elapsed(join_start);
            double total = elapsed(start);

            auto stats = phase_stats();
            unsigned count = 0;
            for (int j = 0; j < nphases; ++j) {
                count += stats.starts[j];
                if (mode.mask && j != drained && !(mode.mask & (1 << j)) && stats.starts[j])
                    throw std::runtime_error("diarizer started outside the selected phase");
            }
            if (count != (mode.joint ? windows : 0)) throw std::runtime_error("missing diarization windows");
            bool same_asr = transcript == ref_asr;
            bool same_diar = !mode.joint || turns == ref_diar;
            bool same_tags = !mode.joint || tags == ref_tags;
            out << pass << ',' << mode.name << ',' << total << ',' << asr_s << ',' << diar_s << ','
                << stats.seconds[mel] << ',' << stats.seconds[enc] << ',' << stats.seconds[dec] << ','
                << stats.boundary_wait_s << ',' << total - asr_s << ',' << count << ',' << stats.starts[mel]
                << ',' << stats.starts[enc] << ',' << stats.starts[dec] << ',' << stats.starts[drained]
                << ',' << turns.size() << ',' << same_asr << ',' << same_diar << ',' << same_tags
                << ',' << join_s << std::endl;
            if (!same_asr || !same_diar || !same_tags) throw std::runtime_error("outputs differ from reference");
        }
    }
    std::cerr << "Reference: " << ref_tags.size() << " words, " << ref_diar.size()
              << " speaker turns, " << windows << " diarization windows\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    try {
        return benchmark(argv, argv[5]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
