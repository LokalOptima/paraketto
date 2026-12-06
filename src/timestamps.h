// Opt-in timestamp diagnostics. TDT emission/duration estimates are not forced
// alignment. Keep the compact model clock distinct from the original WAV clock.
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace paraketto {
struct TimestampSpan { int64_t start_sample = 0, end_sample = 0; };
struct MelKeepRange { int compact_start_frame = 0, source_start_frame = 0, frame_count = 0; };
struct MelSourceMap {
    static constexpr int sample_rate = 16000, hop = 160, encoder_stride = 8;
    int source_samples = 0, valid_frames = 0;
    std::vector<std::pair<int,int>> trims;
    std::vector<MelKeepRange> keeps;
    void assign(int samples, const std::vector<std::pair<int,int>>& removed) {
        source_samples = samples; valid_frames = 0; trims = removed; keeps.clear();
        int previous = 0, total = samples / hop;
        auto keep = [&](int end) {
            if (end > previous) {
                keeps.push_back({valid_frames, previous, end-previous});
                valid_frames += end-previous;
            }
        };
        for (const auto& range : removed) {
            if (range.first < previous || range.second < range.first || range.second > total)
                throw std::invalid_argument("Invalid compact mel source range");
            keep(range.first); previous = range.second;
        }
        keep(total);
    }
    // Starts choose the retained interval on the right of a seam. Ends choose
    // the interval on the left, otherwise the preceding word acquires the pause.
    int64_t source_sample(int compact_frame, bool end) const {
        int frame = std::clamp(compact_frame, 0, valid_frames);
        for (const auto& keep : keeps) {
            int limit = keep.compact_start_frame + keep.frame_count;
            if (frame < limit || (end && frame == limit))
                return int64_t(keep.source_start_frame + frame-keep.compact_start_frame) * hop;
        }
        return keeps.empty() ? 0 : int64_t(keeps.back().source_start_frame + keeps.back().frame_count) * hop;
    }
    std::vector<TimestampSpan> spans(int compact_start, int compact_end, int64_t offset) const {
        std::vector<TimestampSpan> result;
        compact_start = std::clamp(compact_start,0,valid_frames);
        compact_end = std::clamp(compact_end,compact_start,valid_frames);
        for (const auto& keep : keeps) {
            int start = std::max(compact_start,keep.compact_start_frame);
            int end = std::min(compact_end,keep.compact_start_frame+keep.frame_count);
            if (end <= start) continue;
            int64_t base = offset + int64_t(keep.source_start_frame-keep.compact_start_frame)*hop;
            result.push_back({base+int64_t(start)*hop,base+int64_t(end)*hop});
        }
        return result;
    }
};
struct TimestampChunk {
    int index = 0, encoder_frames = 0;
    int64_t source_start_sample = 0, source_end_sample = 0;
    MelSourceMap map;
};
struct TimestampToken {
    int id = 0, chunk = 0, frame = 0, predicted_step = 0, advance_frames = 0;
    int refined_start_frame = 0, refined_end_frame = 0;
    std::string piece;
    bool punctuation_adjusted = false, punctuation_anchor_end = false;
};
struct TimestampWord {
    std::string word;
    size_t token_begin = 0, token_end = 0;
};
inline std::string timestamp_json_escape(const std::string& text) {
    std::string result;
    static const char* hex = "0123456789abcdef";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') { result += '\\'; result += char(c); }
        else if (c < 32) { result += "\\u00"; result += hex[c>>4]; result += hex[c&15]; }
        else result += char(c);
    }
    return result;
}
inline bool timestamp_punctuation(const std::string& text) {
    auto first = text.find_first_not_of(' '), last = text.find_last_not_of(' ');
    if (first == std::string::npos) return false;
    auto piece = text.substr(first,last-first+1);
    // NVIDIA's single-character Unicode punctuation set for the pinned
    // Parakeet vocabularies. Currency and math symbols are not punctuation.
    static const std::vector<std::string> punctuation = {"!", "%", "'", ",", "-", ".", "/", ":", "?", "¡", "¿"};
    return std::find(punctuation.begin(),punctuation.end(),piece) != punctuation.end();
}
struct TimestampDiagnostics {
    bool enabled = false;
    int64_t source_samples = 0;
    std::vector<TimestampChunk> chunks;
    std::vector<TimestampToken> tokens;
    void reset(bool collect, int64_t samples) {
        enabled = collect; source_samples = samples; chunks.clear(); tokens.clear();
    }
    void token(int id, const std::string& piece, int chunk, int frame, int step, int advance) {
        TimestampToken value{id,chunk,frame,step,advance,frame,frame+step,piece,false,false};
        if (!tokens.empty() && tokens.back().chunk == chunk && timestamp_punctuation(piece)) {
            value.refined_start_frame = value.refined_end_frame = tokens.back().refined_end_frame;
            value.punctuation_adjusted = true;
            value.punctuation_anchor_end = tokens.back().punctuation_anchor_end ||
                tokens.back().refined_end_frame > tokens.back().refined_start_frame;
        }
        tokens.push_back(std::move(value));
    }
    std::vector<TimestampWord> words() const {
        std::vector<TimestampWord> result;
        TimestampWord current;
        bool pending_boundary = false;
        auto flush = [&] { if (!current.word.empty()) result.push_back(current); current = {}; };
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto& token = tokens[i];
            bool boundary = pending_boundary || (!token.piece.empty() && token.piece.front() == ' ');
            if (i && token.chunk != tokens[i-1].chunk) flush();
            size_t begin = token.piece.find_first_not_of(' ');
            if (begin == std::string::npos) { pending_boundary = true; continue; }
            if (boundary && !timestamp_punctuation(token.piece)) flush();
            pending_boundary = false;
            if (current.word.empty()) current.token_begin = i;
            current.word += token.piece.substr(begin); current.token_end = i+1;
        }
        flush(); return result;
    }
    static double ms(int64_t sample) { return double(sample)*1000/MelSourceMap::sample_rate; }
    double legacy_start(const TimestampToken& token) const {
        return ms(chunks.at(token.chunk).source_start_sample) + token.frame*80.0;
    }
    int64_t source_start(const TimestampToken& token, bool raw = false) const {
        const auto& chunk = chunks.at(token.chunk);
        int frame = raw ? token.frame : token.refined_start_frame;
        return chunk.source_start_sample + chunk.map.source_sample(frame*8,!raw && token.punctuation_adjusted && token.punctuation_anchor_end);
    }
    int64_t source_end(const TimestampToken& token, bool raw = false) const {
        const auto& chunk = chunks.at(token.chunk);
        int start = raw ? token.frame : token.refined_start_frame;
        int end = raw ? token.frame+token.predicted_step : token.refined_end_frame;
        // Preserve a zero duration even at a discontinuous compaction seam.
        if (start == end) return source_start(token,raw);
        return chunk.source_start_sample + chunk.map.source_sample(end*8,true);
    }
    std::vector<TimestampSpan> source_spans(size_t begin, size_t end) const {
        if (begin == end) return {};
        const auto& first = tokens.at(begin); const auto& last = tokens.at(end-1);
        const auto& chunk = chunks.at(first.chunk);
        return chunk.map.spans(first.refined_start_frame*8,last.refined_end_frame*8,chunk.source_start_sample);
    }
    static void write_spans(std::ostream& out, const std::vector<TimestampSpan>& spans) {
        out << '[';
        for (size_t i=0; i<spans.size(); ++i) {
            if (i) out << ',';
            out << "{\"start_ms\":" << ms(spans[i].start_sample) << ",\"end_ms\":" << ms(spans[i].end_sample) << '}';
        }
        out << ']';
    }
    std::string json() const {
        std::ostringstream out; out.precision(12);
        out << "{\"version\":1,\"sample_rate\":16000,\"encoder_frame_ms\":80,"
            "\"timing_kind\":\"TDT emission and predicted-duration estimates, not forced alignment\","
            "\"duration_zero_policy\":\"preserve\",\"max_symbols_per_frame\":2,\"blank_zero_advances\":true,\"chunks\":[";
        for (size_t i=0; i<chunks.size(); ++i) {
            if (i) out << ',';
            const auto& chunk = chunks[i];
            out << "{\"index\":" << chunk.index << ",\"source_start_sample\":" << chunk.source_start_sample
                << ",\"source_end_sample\":" << chunk.source_end_sample << ",\"mel_frames\":" << chunk.map.valid_frames
                << ",\"encoder_frames\":" << chunk.encoder_frames << ",\"trimmed_ranges\":[";
            for (size_t j=0; j<chunk.map.trims.size(); ++j) {
                if (j) out << ',';
                out << "{\"start_sample\":" << chunk.source_start_sample+int64_t(chunk.map.trims[j].first)*160
                    << ",\"end_sample\":" << chunk.source_start_sample+int64_t(chunk.map.trims[j].second)*160 << '}';
            }
            out << "],\"keep_ranges\":[";
            for (size_t j=0; j<chunk.map.keeps.size(); ++j) {
                if (j) out << ',';
                const auto& keep = chunk.map.keeps[j];
                out << "{\"compact_start_frame\":" << keep.compact_start_frame << ",\"source_start_frame\":" << keep.source_start_frame
                    << ",\"frame_count\":" << keep.frame_count << '}';
            }
            out << "]}";
        }
        out << "],\"tokens\":[";
        for (size_t i=0; i<tokens.size(); ++i) {
            if (i) out << ',';
            const auto& token = tokens[i];
            out << "{\"id\":" << token.id << ",\"piece\":\"" << timestamp_json_escape(token.piece) << "\",\"chunk\":" << token.chunk
                << ",\"frame\":" << token.frame << ",\"predicted_step\":" << token.predicted_step << ",\"advance_frames\":" << token.advance_frames
                << ",\"compact_start_ms\":" << token.frame*80 << ",\"legacy_start_ms\":" << legacy_start(token)
                << ",\"raw_source_start_ms\":" << ms(source_start(token,true)) << ",\"raw_source_duration_end_ms\":" << ms(source_end(token,true))
                << ",\"source_start_ms\":" << ms(source_start(token)) << ",\"source_duration_end_ms\":" << ms(source_end(token))
                << ",\"punctuation_adjusted\":" << (token.punctuation_adjusted ? "true" : "false") << ",\"source_spans\":";
            write_spans(out,source_spans(i,i+1)); out << '}';
        }
        auto grouped = words();
        out << "],\"words\":[";
        for (size_t i=0; i<grouped.size(); ++i) {
            if (i) out << ',';
            const auto& word = grouped[i]; const auto& first = tokens[word.token_begin]; const auto& last = tokens[word.token_end-1];
            const auto* next = i+1 < grouped.size() ? &tokens[grouped[i+1].token_begin] : nullptr;
            out << "{\"word\":\"" << timestamp_json_escape(word.word) << "\",\"token_begin\":" << word.token_begin << ",\"token_end\":" << word.token_end
                << ",\"legacy_start_ms\":" << legacy_start(first) << ",\"source_start_ms\":" << ms(source_start(first))
                << ",\"legacy_next_start_end_ms\":" << (next ? legacy_start(*next) : ms(source_samples))
                << ",\"source_next_start_end_ms\":" << (next ? ms(source_start(*next)) : ms(source_samples))
                << ",\"source_duration_end_ms\":" << ms(source_end(last)) << ",\"source_spans\":";
            write_spans(out,source_spans(word.token_begin,word.token_end)); out << '}';
        }
        out << "]}"; return out.str();
    }
};
} // namespace paraketto
