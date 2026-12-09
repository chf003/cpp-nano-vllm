#pragma once

#include "compute/dtype.hpp"
#include "nlohmann/json_fwd.hpp"
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace model {

using json = nlohmann::json;

inline f32 bf16_to_f32(uint16_t value) {
    // BF16 + 16bit fraction = fp32
    // bf16: s + 8bit exponent + 7bit fraction
    // fp32: s + 8bit exponent + 23bit fraction
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    return std::bit_cast<float>(bits);
}

struct SafeTensorMetadata {
    std::string dtype;
    std::vector<size_t> shape;
    u64 offset;
    u64 num_bytes;

    static SafeTensorMetadata parse_from_json(const json &metadata,
                                              const std::string &tensor_name,
                                              const size_t data_offset) {
        const auto &tensor = metadata.at(tensor_name);
        auto dtype = tensor.at("dtype").get<std::string>();
        auto shape = tensor.at("shape").get<std::vector<size_t>>();
        auto offsets = tensor.at("data_offsets").get<std::vector<u64>>();
        u64 num_bytes = offsets.at(1) - offsets.at(0);
        u64 offset = data_offset + offsets.at(0);

        return SafeTensorMetadata{dtype, std::move(shape), offset, num_bytes};
    }
};

class SafeTensorReader {
  public:
    explicit SafeTensorReader(std::filesystem::path &path);
    const SafeTensorMetadata &metadata(const std::string &name) const {
        return _metadata.at(name);
    }
    bool contains(const std::string &name) const {
        return _metadata.contains(name);
    }
    std::vector<f32> read_tensor_f32(const std::string &name);

  private:
    std::ifstream _file;
    size_t _data_offset;
    std::unordered_map<std::string, SafeTensorMetadata> _metadata;
};

} // namespace model
