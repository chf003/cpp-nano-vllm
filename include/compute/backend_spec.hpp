#pragma once

#include "compute/backend_kind.hpp"
#include <cstddef>

namespace YAML {
class Node;
}

namespace compute {
struct BackendSpec {
    BackendKind kind = BackendKind::CPU;
    // reserve part of memory for system usage
    size_t recommended_working_size_bytes = size_t{16} * 1024 * 1024 * 1024;
    size_t max_buffer_bytes = 1024 * 1024 * 1024;

    static BackendSpec from_yaml(const YAML::Node &node);
};
} // namespace compute
