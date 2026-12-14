#pragma once

#include "compute/backend_kind.hpp"
#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>

namespace YAML {
class Node;
}

namespace compute {
struct BackendSpec {
    BackendKind kind = BackendKind::CPU;
    // reserve part of memory for system usage
    size_t recommended_working_size_bytes = size_t{16} * 1024 * 1024 * 1024;
    size_t max_buffer_bytes = size_t{16} * 1024 * 1024 * 1024;
    std::optional<std::filesystem::path> metallib_path;

    static BackendSpec from_yaml(const YAML::Node &node);
    void validate() {
        if (recommended_working_size_bytes == 0) {
            throw std::invalid_argument(
                "recommended working size bytes must >0");
        }

        if (max_buffer_bytes == 0) {
            throw std::invalid_argument("max buffer bytes must >0");
        }
    }
};
} // namespace compute
