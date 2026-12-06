#include "diarization.h"
#include "paraketto.h"
#include <cuda_profiler_api.h>
#include <sys/resource.h>
#include <fstream>
#include <iostream>

using namespace paraketto;
using Clock = std::chrono::steady_clock;
struct Mode {
    std::string name;
    int width = 2;
    bool joint = true, speaker_only = false, ahead = false, graphs = true;
    bool asr_high = true, diar_high = false;
    unsigned depth = 0;
};

int main(int argc, char** argv) try {
    if (argc != 7 && argc != 10 && argc != 11)
        throw Error("Usage: bench WAV ASR DIAR OUTPUT q8|fp16 SUITE [WIDTH DEPTH AHEAD [asr|diar|equal]]");
    std::string precision = argv[5], suite = argv[6];
    if (precision != "q8" && precision != "fp16") throw Error("unknown precision");
    auto wav = read_wav(argv[1]);
    Pipeline asr;
    asr.init(Weights::prefetch(argv[2]));
    std::vector<Mode> modes;
    const bool profile = suite == "profile" || suite == "profile-diar", quick = suite == "quick";
    const int width = argc >= 10 ? std::stoi(argv[7]) : 2;
    const int depth = argc >= 10 ? std::stoi(argv[8]) : 2;
    const int ahead = argc >= 10 ? std::stoi(argv[9]) : 0;
    if (width < 1 || width > 64 || depth < 0 || depth > 64 || (ahead != 0 && ahead != 1))
        throw Error("invalid width, depth or lookahead");
    const std::string priority = argc == 11 ? argv[10] : "asr";
    if (priority != "asr" && priority != "diar" && priority != "equal") throw Error("invalid priority");
    const Mode chosen{"selected",width,true,false,bool(ahead),true,priority=="asr",priority=="diar",unsigned(depth)};
    if (suite == "tune") {
        for (int w : {4,8,16,52}) {
            modes.push_back({"depth1",w,true,false,true,true,true,false,1});
            modes.push_back({"depth2",w,true,false,true,true,true,false,2});
            modes.push_back({"equal",w,true,false,true,true,false,false,2});
            modes.push_back({"speaker_high",w,true,false,true,true,false,true,2});
            modes.push_back({"depth4",w,true,false,true,true,true,false,4});
        }
    } else if (suite == "width" || suite == "width-confirm") {
        for (int w : {1,2,3,4,8,16,52}) {
            modes.push_back({"joint",w,true,false,false,true,true,false,2});
            modes.push_back({"asr",w,false,false,false});
        }
    } else if (suite == "final" || suite == "final-confirm") {
        for (int w : {2,4,8,16,52}) {
            modes.push_back({"asr",w,false,false,true});
            modes.push_back({"paced",w,true,false,false,true,true,false,2});
            modes.push_back({"paced_ahead",w,true,false,true,true,true,false,2});
        }
    } else if (suite == "profile-diar") {
        auto isolated = chosen;
        isolated.name = "isolated_diar";
        isolated.joint = false;
        isolated.speaker_only = true;
        modes.push_back(isolated);
    } else if (profile) modes.push_back(chosen);
    else if (quick || suite == "selected" || suite == "selected-confirm") {
        modes = {{"asr",width,false,false,bool(ahead)}, {"asr_fastest_width",52,false,false,true},
                 {"diar",width,false,true},chosen};
    }
    else if (suite == "suite" || suite == "confirm") {
        modes = {{"asr",2,false}, {"asr_ahead",2,false,false,true}, {"diar",2,false,true},
            {"joint"}, {"ahead",2,true,false,true}, {"eager",2,true,false,false,false},
            {"equal_priority",2,true,false,false,true,false}, {"speaker_priority",2,true,false,false,true,false,true},
            {"depth1",2,true,false,false,true,true,false,1}, {"depth2",2,true,false,false,true,true,false,2},
            {"depth4",2,true,false,false,true,true,false,4}};
    } else throw Error("unknown suite");
    if (suite == "confirm" || suite == "width-confirm" || suite == "final-confirm" || suite == "selected-confirm") std::reverse(modes.begin(),modes.end());

    auto ref_text = asr.transcribe(wav.samples.data(),wav.samples.size(),{},true);
    auto ref_times = asr.last_timestamps.json();
    std::vector<SpeakerTurn> ref_turns;
    {
        Diarizer reference(argv[3],{precision == "q8" ? DiarizationPrecision::q8 : DiarizationPrecision::fp16,false,false,0});
        ref_turns = reference.diarize(wav.samples.data(),wav.samples.size());
    }
    const auto ref_words = assign_speakers(asr.last_timestamps,ref_turns);
    const auto ref_json = DiarizedTranscript{ref_text,ref_turns,ref_words}.json();
    auto elapsed = [](auto a,auto b) { return std::chrono::duration<double>(b-a).count(); };
    std::ofstream out;
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.open(argv[4]);
    out << "round,mode,width,ready_s,json_s,first_chunk_s,asr_s,diar_s,join_s,turns,words,rss_kib,resident_gpu_mib,parity,graphs,depth,asr_high,diar_high,ahead\n";
    size_t initial_free,total;
    CUDA_CHECK(cudaMemGetInfo(&initial_free,&total));
    for (int pass=0; pass<(profile ? 1 : (quick || suite == "tune") ? 2 : 4); ++pass) {
        for (size_t j=0; j<modes.size(); ++j) {
            const auto& m = modes[((pass%2 ? modes.size()-1-j : j)+pass/2)%modes.size()];
            DiarizationOptions dopt;
            dopt.precision = precision=="q8" ? DiarizationPrecision::q8 : DiarizationPrecision::fp16;
            dopt.high_priority=m.diar_high; dopt.use_window_graphs=m.graphs; dopt.max_in_flight_windows=m.depth;
            std::unique_ptr<Diarizer> diar;
            if (m.joint || m.speaker_only) {
                diar = std::make_unique<Diarizer>(argv[3],dopt);
                // Exercise both steady graph cache addresses, including for cold rebuilds between modes.
                diar->diarize(wav.samples.data(),std::min(wav.samples.size(),size_t(100*16000)));
            }
            asr.batch.width = m.width;
            asr.prepare_next_chunk = m.ahead;
            asr.cuda_model.use_step_graph = true;
            asr.cuda_model.reuse_prediction_after_blank = true;
            MeetingTimings timing;
            DiarizedTranscript result;
            double first=0;
            if (profile) CUDA_CHECK(cudaProfilerStart());
            auto start=Clock::now();
            auto published=[&](int,int) {if (!first) first=elapsed(start,Clock::now());};
            if (m.joint) result=transcribe_meeting(asr,*diar,wav.samples.data(),wav.samples.size(),published,
                                                   {m.width,m.ahead,m.asr_high},&timing);
            else if (m.speaker_only) {
                result.turns=diar->diarize(wav.samples.data(),wav.samples.size());
                timing.speakers_ready_seconds=elapsed(start,Clock::now());
            } else {
                result.text=asr.transcribe(wav.samples.data(),wav.samples.size(),published,true);
                result.words=assign_speakers(asr.last_timestamps,{});
                timing.asr_ready_seconds=elapsed(start,Clock::now());
            }
            auto ready=Clock::now();
            if (profile) CUDA_CHECK(cudaProfilerStop());
            auto json=result.json();
            auto serialized=Clock::now();
            if (!first && !m.speaker_only) first=timing.asr_ready_seconds;
            if (!m.speaker_only && (result.text!=ref_text || asr.last_timestamps.json()!=ref_times))
                throw Error("native schedule changed ASR text or source timestamps");
            if (m.joint && json!=ref_json) throw Error("native schedule changed labeled output");
            if (m.speaker_only && DiarizedTranscript{ref_text,result.turns,ref_words}.json()!=ref_json)
                throw Error("native schedule changed speaker turns");
            rusage usage{}; getrusage(RUSAGE_SELF,&usage);
            size_t free;
            CUDA_CHECK(cudaMemGetInfo(&free,&total));
            out << pass << ',' << m.name << ',' << m.width << ',' << elapsed(start,ready) << ','
                << elapsed(ready,serialized) << ',' << first << ',' << timing.asr_ready_seconds << ','
                << timing.speakers_ready_seconds << ',' << timing.join_seconds << ',' << result.turns.size()
                << ',' << result.words.size() << ',' << usage.ru_maxrss << ',' << (total-free)/1048576.0
                << ",1," << m.graphs << ',' << m.depth << ',' << m.asr_high << ',' << m.diar_high
                << ',' << m.ahead << std::endl;
        }
    }
} catch(const std::exception& e) {std::cerr << e.what() << '\n';return 1;}
