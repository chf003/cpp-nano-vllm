#pragma once

#include "compute/backend_kind.hpp"
#include <cstddef>
#include <filesystem>
#include <optional>

namespace YAML {
class Node;
}

namespace compute {
struct BackendSpec {
    BackendKind kind = BackendKind::CPU;
    // reserve part of memory for system usage
    size_t recommended_working_size_bytes = size_t{16} * 1024 * 1024 * 1024;
    size_t max_buffer_bytes = 1024 * 1024 * 1024;
    std::optional<std::filesystem::path> metallib_path;

    static BackendSpec from_yaml(const YAML::Node &node);
};
} // namespace compute
