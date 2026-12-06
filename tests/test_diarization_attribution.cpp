#include "diarization.h"
#include "common.h"
#include <iostream>
#include <stdexcept>
using namespace paraketto;
int main() try {
    TimestampDiagnostics timing;
    timing.reset(true,8000);
    MelSourceMap map;
    map.assign(8000,{{8,16}});
    timing.chunks.push_back({0,6,0,8000,map});
    timing.token(1," spanning",0,0,2,2);
    timing.token(2," point",0,2,0,0);
    timing.token(3," unassigned",0,4,0,0);
    std::vector<SpeakerTurn> turns{{2,2560,3840},{1,640,1280},{3,1280,2560},
                                   {1,0,800},{4,3840,4000}};
    auto words=assign_speakers(timing,turns);
    try {
        assign_speakers(timing, {{9, 0, 10}});
        throw std::runtime_error("invalid speaker accepted");
    } catch (const Error&) {}
    TimestampDiagnostics missing_chunk;
    missing_chunk.token(1, "word", 0, 0, 1, 1);
    try {
        assign_speakers(missing_chunk, {});
        throw std::runtime_error("missing token chunk accepted");
    } catch (const Error&) {}
    if (words.size()!=3 || words[0].speaker_mask!=3 || words[0].source_spans.size()!=2 ||
        words[0].start_sample!=0 || words[0].end_sample!=3840)
        throw std::runtime_error("compacted span, merged same-speaker turns or overlap tie differs");
    if (words[1].speaker_mask!=8 || words[1].start_sample!=3840 || words[1].end_sample!=3840 ||
        !words[1].source_spans.empty() || words[2].speaker_mask)
        throw std::runtime_error("half-open point attribution or uncovered word differs");
    auto json=DiarizedTranscript{"quoted \"turn\"\n",turns,words}.json();
    if (json.find("\"speakers\":[1,2]")==std::string::npos ||
        json.find("quoted \\\"turn\\\"\\u000a")==std::string::npos ||
        json.find("\"speakers\":[]")==std::string::npos)
        throw std::runtime_error("structured output differs");
    DiarizedTranscript transcript;
    if (!transcript.speaker_text().empty()) throw std::runtime_error("silence has speaker text");
    transcript.words = {
        {"Hello!", 0, 0, {}, 0}, {"Who", 0, 0, {}, 1}, {"called?", 0, 0, {}, 1},
        {"Maybe", 0, 0, {}, 131}, {"us.", 0, 0, {}, 131}, {"Sí.", 0, 0, {}, 2},
        {"Thanks.", 0, 0, {}, 1}
    };
    if (transcript.speaker_text() != "S?: Hello!\nS1: Who called?\nS1 or S2 or S8: Maybe us.\nS2: Sí.\nS1: Thanks.")
        throw std::runtime_error("speaker labels, turn boundaries or word text differ");
    std::cout << "PASS: discontinuous spans, overlap, silence, point boundaries, unknowns and escaped JSON\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
