#pragma once
#include <stdexcept>
#include <string_view>
namespace compute {

enum class BackendKind {
    Metal,
    CPU,
};

inline std::string_view backend_name(BackendKind kind) {
    switch (kind) {
    case compute::BackendKind::CPU:
        return "cpu";
    case compute::BackendKind::Metal:
        return "metal";
    }
    throw std::invalid_argument("Backend not supported");
}

inline BackendKind backend_kind_from_string(std::string_view kind) {
    // suppose kind is in lower case
    if (kind == "cpu") {
        return BackendKind::CPU;
    } else if (kind == "metal") {
        return BackendKind::Metal;
    } else {
        throw std::invalid_argument("backend kind not supported");
    }
}
} // namespace compute
