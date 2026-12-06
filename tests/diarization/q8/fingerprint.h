#pragma once
extern "C" {
#include <libavutil/mem.h>
#include <libavutil/sha.h>
}
#include <array>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// The four digests compare runs in fresh processes on the same host. Hash turn
// fields separately so tuple padding and object representations cannot leak in.
inline void fingerprint_q8_reference(const std::string& path, const std::string& text,
                                     const std::string& timestamps,
                                     const std::vector<std::tuple<int,double,double>>& turns,
                                     const std::vector<unsigned>& labels) {
    std::unique_ptr<AVSHA, decltype(&av_free)> sha(av_sha_alloc(), av_free);
    if (!sha) throw std::bad_alloc();
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    auto begin = [&] {
        if (av_sha_init(sha.get(), 256) < 0) throw std::runtime_error("SHA-256 unavailable");
    };
    auto append = [&](const void* data, size_t bytes) {
        av_sha_update(sha.get(), static_cast<const uint8_t*>(data), bytes);
    };
    auto finish = [&] {
        std::array<uint8_t,32> digest{};
        av_sha_final(sha.get(), digest.data());
        constexpr char hex[] = "0123456789abcdef";
        for (auto v : digest) out << hex[v >> 4] << hex[v & 15];
        out << '\n';
    };
    for (const auto* str : {&text, &timestamps}) {
        begin();
        append(str->data(), str->size());
        finish();
    }
    begin();
    for (const auto& [id, start, end] : turns) {
        append(&id, sizeof(id));
        append(&start, sizeof(start));
        append(&end, sizeof(end));
    }
    finish();
    begin();
    if (!labels.empty()) append(labels.data(), labels.size() * sizeof(labels.front()));
    finish();
}
