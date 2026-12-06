#include "timestamps.h"
#include <cassert>
#include <iostream>
using namespace paraketto;

int main() {
    {
        MelSourceMap map; map.assign(16000,{});
        assert(map.valid_frames == 100);
        assert(map.source_sample(0,false) == 0 && map.source_sample(8,false) == 1280);
        assert(map.source_sample(1000,true) == 16000);
        auto spans = map.spans(0,100,0);
        assert(spans.size() == 1 && spans[0].start_sample == 0 && spans[0].end_sample == 16000);
    }
    {
        MelSourceMap map; map.assign(600*160+73,{{16,516}});
        assert(map.valid_frames == 100);
        assert(map.source_sample(16,false) == 516*160);
        assert(map.source_sample(16,true) == 16*160);
        auto crossing = map.spans(8,24,1000);
        assert(crossing.size() == 2);
        assert(crossing[0].start_sample == 1000+8*160 && crossing[0].end_sample == 1000+16*160);
        assert(crossing[1].start_sample == 1000+516*160 && crossing[1].end_sample == 1000+524*160);
        assert(map.spans(16,16,0).empty());
        bool invalid = false;
        try { map.assign(100,{{0,10}}); } catch (const std::invalid_argument&) { invalid = true; }
        assert(invalid);
    }
    {
        TimestampDiagnostics d; d.reset(true,200000);
        MelSourceMap map; map.assign(600*160,{{16,516}});
        d.chunks.push_back({0,13,100000,196000,map});
        d.token(1," word",0,1,1,1);
        d.token(2,".",0,12,1,1); // Late punctuation must not inherit the pause.
        assert(d.tokens[1].punctuation_adjusted);
        assert(d.source_end(d.tokens[0]) == 100000+16*160);
        assert(d.source_start(d.tokens[1]) == d.source_end(d.tokens[0]));
        assert(d.source_end(d.tokens[1]) == d.source_end(d.tokens[0]));
        assert(d.source_start(d.tokens[1],true) > d.source_start(d.tokens[1]));
        d.token(3," next",0,2,0,0); // Exact seam and zero duration.
        assert(d.source_start(d.tokens[2]) == 100000+516*160);
        assert(d.source_end(d.tokens[2]) == d.source_start(d.tokens[2]));
        assert(d.source_spans(2,3).empty());
        d.token(4,"!",0,3,0,0);
        assert(d.source_end(d.tokens[3]) == d.source_end(d.tokens[2]));
        auto words = d.words();
        assert(words.size() == 2 && words[0].word == "word." && words[1].word == "next!");
        auto first = d.source_spans(words[0].token_begin,words[0].token_end);
        assert(first.size() == 1 && first[0].end_sample == 100000+16*160);
        auto json = d.json();
        assert(json.find("\"predicted_step\":0") != std::string::npos);
        assert(json.find("\"duration_zero_policy\":\"preserve\"") != std::string::npos);
    }
    {
        TimestampDiagnostics d; d.reset(true,320000);
        MelSourceMap map; map.assign(16000,{});
        d.chunks.push_back({0,13,0,16000,map});
        d.chunks.push_back({1,13,300000,316000,map});
        d.token(1," ",0,0,0,0);
        d.token(2," café",0,1,1,1);
        d.token(3,"s",0,2,0,0);
        d.token(4,"!",0,8,1,1);
        d.token(5,"世界",1,12,4,4);
        auto words = d.words();
        assert(words.size() == 2 && words[0].word == "cafés!" && words[1].word == "世界");
        assert(words[0].token_begin == 1 && words[0].token_end == 4);
        assert(words[1].token_begin == 4 && words[1].token_end == 5);
        assert(d.source_end(d.tokens.back()) == 316000);
        auto spans = d.source_spans(4,5);
        assert(spans.size() == 1 && spans[0].start_sample >= 300000 && spans[0].end_sample == 316000);
        assert(timestamp_json_escape("café\n\"\\") == "café\\u000a\\\"\\\\");
    }
    {
        assert(timestamp_punctuation(" ,") && timestamp_punctuation(" ¡"));
        assert(!timestamp_punctuation("$") && !timestamp_punctuation("+") && !timestamp_punctuation("¡¡"));
        TimestampDiagnostics d; d.reset(true,16000);
        MelSourceMap map; map.assign(16000,{}); d.chunks.push_back({0,13,0,16000,map});
        d.token(1," Hello",0,1,1,1);
        d.token(2," ,",0,9,0,0);
        d.token(3," ",0,10,0,0);
        d.token(4,"world",0,10,1,1);
        auto words = d.words();
        assert(words.size() == 2 && words[0].word == "Hello," && words[1].word == "world");
        assert(d.tokens[1].punctuation_adjusted && d.source_end(d.tokens[1]) == d.source_end(d.tokens[0]));
    }
    std::cout << "PASS: source compaction seams, zero durations, punctuation, chunk bounds and UTF-8 BPE grouping\n";
}
