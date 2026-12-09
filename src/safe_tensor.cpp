#include "model/safe_tensor.hpp"
#include "compute/tensor.hpp"
#include <stdexcept>

namespace model {

using json = nlohmann::json;

SafeTensorReader::SafeTensorReader(std::filesystem::path &path)
    : _file(std::ifstream(path, std::ios::binary)) {
    if (!_file.is_open()) {
        throw std::runtime_error("Failed to open model file");
    }
    // read N
    u64 header_size;
    _file.read(reinterpret_cast<char *>(&header_size), sizeof(header_size));
    if (!_file) {
        throw std::runtime_error("Failed to read header size");
    }
    _data_offset = 8 + header_size;

    // read Tensor configs
    std::string header(header_size, '\0');
    _file.read(header.data(), header_size);
    if (!_file) {
        throw std::runtime_error("Failed to read JSON header");
    }

    // parse to json
    json metadata = json::parse(header);

    // load meta data
    for (const auto &[name, info] : metadata.items()) {
        if (name == "__metadata__") {
            continue;
        }

        SafeTensorMetadata tensor_metadata =
            SafeTensorMetadata::parse_from_json(metadata, name, _data_offset);
        _metadata.emplace(std::move(name), std::move(tensor_metadata));
    }
}

std::vector<f32> SafeTensorReader::read_tensor_f32(const std::string &name) {
    // retreat tensor metadata
    auto it = _metadata.find(name);
    if (it == _metadata.end()) {
        throw std::invalid_argument("tensor not in weight file");
    }

    SafeTensorMetadata &meta = it->second;
    if (meta.dtype != "BF16") {
        throw std::invalid_argument("Expected BF16 tensor");
    }
    const size_t numel = compute::checked_mul(meta.shape);
    if (meta.num_bytes % 2 != 0 || meta.num_bytes / 2 != numel) {
        throw std::runtime_error("Tensor byte count does not match shape");
    }

    std::vector<std::byte> raw(meta.num_bytes);
    _file.seekg(meta.offset, std::ios::beg);
    _file.read(reinterpret_cast<char *>(raw.data()), meta.num_bytes);
    if (!_file) {
        throw std::runtime_error("Failed to read tensor");
    }

    // convert to fp32
    std::vector<f32> values(numel);
    for (size_t i = 0; i < numel; ++i) {
        const auto lo = std::to_integer<std::uint32_t>(raw[2 * i]);
        const auto hi = std::to_integer<std::uint32_t>(raw[2 * i + 1]);

        const auto bf16_bits = static_cast<std::uint16_t>(lo | (hi << 8));

        values[i] = bf16_to_f32(bf16_bits);
    }

    return std::move(values);
}

} // namespace model
