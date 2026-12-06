#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

namespace paraketto::diarization {

// Minimal, read-only view of the GGUF v3 types used by the released Q8_0 diarizer.
class SortformerGguf {
public:
    explicit SortformerGguf(const std::string& path);
    const uint8_t* tensor(const std::string& name, uint32_t type,
                          std::initializer_list<uint64_t> shape) const;
    uint32_t integer(const std::string& name) const;
    float real(const std::string& name) const;
    std::string string(const std::string& name) const;
    bool boolean(const std::string& name) const;

private:
    struct Tensor { uint32_t type; uint64_t offset; std::vector<uint64_t> shape; };
    struct Value { uint32_t type; size_t position; };
    std::vector<uint8_t> bytes_;
    std::unordered_map<std::string, Tensor> tensors_;
    std::unordered_map<std::string, Value> metadata_;
    size_t cursor_ = 0, data_offset_ = 0;
    template<class T> T read();
    std::string read_string();
    void skip_value(uint32_t type);
    size_t value(const std::string& key, uint32_t type) const;
};

} // namespace paraketto::diarization
