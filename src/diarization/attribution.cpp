#include "diarization.h"
#include "common.h"
#include <array>
#include <sstream>

namespace paraketto {
std::vector<SpeakerWord> assign_speakers(const TimestampDiagnostics& timing,
                                         const std::vector<SpeakerTurn>& turns) {
    std::array<std::vector<TimestampSpan>,8> by_speaker;
    for (const auto& turn : turns) {
        if (turn.speaker < 1 || turn.speaker > int(by_speaker.size()) ||
            turn.start_sample < 0 || turn.end_sample < turn.start_sample)
            throw Error("invalid diarization turn");
        by_speaker[turn.speaker-1].push_back({turn.start_sample,turn.end_sample});
    }
    for (auto& ranges : by_speaker) {
        std::sort(ranges.begin(),ranges.end(),[](auto a, auto b) { return a.start_sample < b.start_sample; });
        size_t used = 0;
        for (auto span : ranges) {
            if (used && span.start_sample <= ranges[used-1].end_sample)
                ranges[used-1].end_sample = std::max(ranges[used-1].end_sample,span.end_sample);
            else ranges[used++] = span;
        }
        ranges.resize(used);
    }
    std::vector<SpeakerWord> words;
    for (const auto& word : timing.words()) {
        const auto& first = timing.tokens[word.token_begin];
        if (static_cast<size_t>(first.chunk) >= timing.chunks.size())
            throw Error("word refers to a missing timestamp chunk");
        auto spans = timing.source_spans(word.token_begin,word.token_end);
        int64_t start = timing.source_start(first);
        int64_t end = timing.source_end(timing.tokens.at(word.token_end-1));
        unsigned mask = 0;
        int64_t best = 0;
        for (unsigned s=0; s<by_speaker.size(); ++s) {
            const auto& ranges = by_speaker[s];
            auto overlap = [&](TimestampSpan span) {
                int64_t length = 0;
                auto it = std::lower_bound(ranges.begin(),ranges.end(),span.start_sample,
                    [](TimestampSpan r, int64_t t) { return r.end_sample <= t; });
                while (it != ranges.end() && it->start_sample < span.end_sample) {
                    length += std::min(it->end_sample,span.end_sample) - std::max(it->start_sample,span.start_sample);
                    ++it;
                }
                return length;
            };
            // Zero-duration emissions retain their timestamp and use a point
            // lookup on the original timeline solely for speaker attribution.
            int64_t length = spans.empty() ? overlap({start,start+1}) : 0;
            for (auto span : spans) length += overlap(span);
            if (length > best) { mask = 0; best = length; }
            if (length && length == best) mask |= 1u << s;
        }
        words.push_back({word.word,start,end,std::move(spans),mask});
    }
    return words;
}

std::string DiarizedTranscript::speaker_text() const {
    std::ostringstream out;
    for (size_t i = 0; i < words.size(); ++i) {
        const auto& word = words[i];
        if (i == 0 || word.speaker_mask != words[i - 1].speaker_mask) {
            if (i) out << '\n';
            if (word.speaker_mask == 0) out << "S?";
            bool first = true;
            for (unsigned s = 0; s < 8; ++s) {
                if (!(word.speaker_mask & (1u << s))) continue;
                if (!first) out << " or ";
                out << 'S' << s + 1;
                first = false;
            }
            out << ':';
        }
        out << ' ' << word.word;
    }
    return out.str();
}

std::string DiarizedTranscript::json() const {
    return json({});
}

std::string DiarizedTranscript::json(const std::string& file) const {
    std::ostringstream out;
    out << '{';
    if (!file.empty()) out << "\"file\":\"" << timestamp_json_escape(file) << "\",";
    out << "\"sample_rate\":16000,\"text\":\"" << timestamp_json_escape(text) << "\",\"turns\":[";
    for (size_t i=0; i<turns.size(); ++i) {
        const auto& t = turns[i];
        if (i) out << ',';
        out << "{\"speaker\":" << t.speaker << ",\"start_sample\":" << t.start_sample
            << ",\"end_sample\":" << t.end_sample << '}';
    }
    out << "],\"words\":[";
    for (size_t i=0; i<words.size(); ++i) {
        const auto& w = words[i];
        if (i) out << ',';
        out << "{\"word\":\"" << timestamp_json_escape(w.word) << "\",\"start_sample\":" << w.start_sample
            << ",\"end_sample\":" << w.end_sample << ",\"speakers\":[";
        bool first = true;
        for (int s=0; s<8; ++s) if (w.speaker_mask & (1u<<s)) {
            if (!first) out << ',';
            out << s+1;
            first = false;
        }
        out << "],\"source_spans\":[";
        for (size_t j=0; j<w.source_spans.size(); ++j) {
            if (j) out << ',';
            out << "[" << w.source_spans[j].start_sample << ',' << w.source_spans[j].end_sample << "]";
        }
        out << "]}";
    }
    out << "]}";
    return out.str();
}
}
