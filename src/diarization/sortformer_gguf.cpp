#include "sortformer_gguf.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace paraketto::diarization {
namespace {
[[noreturn]] void malformed(const std::string& why) {
    throw std::runtime_error("Nemotron GGUF: " + why);
}
template<class T> T unaligned(const uint8_t* src) {
    T result;
    std::memcpy(&result, src, sizeof(result));
    return result;
}
}

template<class T> T SortformerGguf::read() {
    if (sizeof(T) > bytes_.size() - cursor_) malformed("truncated header");
    const T result = unaligned<T>(bytes_.data() + cursor_);
    cursor_ += sizeof(T);
    return result;
}

std::string SortformerGguf::read_string() {
    const auto length = read<uint64_t>();
    if (length > bytes_.size() - cursor_) malformed("truncated string");
    std::string result(reinterpret_cast<const char*>(bytes_.data() + cursor_), size_t(length));
    cursor_ += size_t(length);
    return result;
}

void SortformerGguf::skip_value(uint32_t type) {
    static constexpr size_t widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type >= sizeof(widths)/sizeof(widths[0])) malformed("unknown metadata type");
    if (type == 8) { (void) read_string(); return; }
    if (type == 9) {
        const auto element_type = read<uint32_t>();
        const auto count = read<uint64_t>();
        if (element_type == 9 || count > bytes_.size() - cursor_) malformed("invalid array");
        for (uint64_t i = 0; i < count; ++i) skip_value(element_type);
        return;
    }
    if (widths[type] > bytes_.size() - cursor_) malformed("truncated metadata");
    cursor_ += widths[type];
}

SortformerGguf::SortformerGguf(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) malformed("cannot open " + path);
    const auto length = in.tellg();
    if (length < 24 || uint64_t(length) > std::numeric_limits<size_t>::max()) malformed("invalid file size");
    bytes_.resize(size_t(length));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(bytes_.data()), length)) malformed("file read failed");
    if (read<uint32_t>() != 0x46554747 || read<uint32_t>() != 3) malformed("expected GGUF version 3");
    const auto nt = read<uint64_t>(), nk = read<uint64_t>();
    if (nt > bytes_.size() / 24 || nk > bytes_.size() / 13) malformed("invalid directory length");
    for (uint64_t i = 0; i < nk; ++i) {
        auto key = read_string();
        const auto type = read<uint32_t>();
        if (!metadata_.emplace(std::move(key), Value{type, cursor_}).second) malformed("duplicate metadata");
        skip_value(type);
    }
    for (uint64_t i = 0; i < nt; ++i) {
        auto name = read_string();
        const auto dims = read<uint32_t>();
        if (!dims || dims > 4) malformed("invalid rank for " + name);
        Tensor tensor{};
        for (uint32_t j = 0; j < dims; ++j) tensor.shape.push_back(read<uint64_t>());
        tensor.type = read<uint32_t>();
        tensor.offset = read<uint64_t>();
        if (!tensors_.emplace(std::move(name), std::move(tensor)).second) malformed("duplicate tensor");
    }
    const size_t alignment = metadata_.count("general.alignment") ? integer("general.alignment") : 32;
    if (!alignment || alignment > 4096 || (alignment & (alignment - 1))) malformed("invalid alignment");
    data_offset_ = (cursor_ + alignment - 1) & ~(alignment - 1);
    if (data_offset_ > bytes_.size()) malformed("missing tensor data");
}

size_t SortformerGguf::value(const std::string& key, uint32_t type) const {
    const auto item = metadata_.find(key);
    if (item == metadata_.end() || item->second.type != type) malformed("incorrect or missing " + key);
    return item->second.position;
}
uint32_t SortformerGguf::integer(const std::string& key) const {
    return unaligned<uint32_t>(bytes_.data() + value(key, 4));
}
float SortformerGguf::real(const std::string& key) const {
    return unaligned<float>(bytes_.data() + value(key, 6));
}
bool SortformerGguf::boolean(const std::string& key) const {
    return bytes_[value(key, 7)] != 0;
}
std::string SortformerGguf::string(const std::string& key) const {
    const uint8_t* p = bytes_.data() + value(key, 8);
    return {reinterpret_cast<const char*>(p + 8), size_t(unaligned<uint64_t>(p))};
}

const uint8_t* SortformerGguf::tensor(const std::string& name, uint32_t type,
                                      std::initializer_list<uint64_t> shape) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) malformed("missing " + name);
    const auto& t = found->second;
    if (t.type != type || !std::equal(t.shape.begin(), t.shape.end(), shape.begin(), shape.end()))
        malformed("incorrect type or shape for " + name);
    uint64_t n = 1;
    for (uint64_t dimension : shape) {
        if (!dimension || dimension > UINT64_MAX / n) malformed("invalid shape for " + name);
        n *= dimension;
    }
    const uint64_t unit = type == 8 ? 34 : type == 1 ? 2 : 4;
    if (type == 8) {
        if ((*shape.begin() % 32) != 0) malformed("incomplete Q8_0 block in " + name);
        n /= 32;
    }
    const auto available = bytes_.size() - data_offset_;
    if (t.offset > available || n > (available - t.offset) / unit) malformed("truncated " + name);
    return bytes_.data() + data_offset_ + t.offset;
}
} // namespace paraketto::diarization
