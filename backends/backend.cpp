#include "compute/backend.hpp"
#include "compute/backend_spec.hpp"
#include "compute/cpu_backend.hpp"
#include "compute/metal_backend.hpp"
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace compute {

std::unique_ptr<Backend> create_backend(BackendSpec backend_spec) {
    BackendKind kind = backend_spec.kind;
    switch (kind) {
    case compute::BackendKind::CPU:
        return std::make_unique<CPUBackend>();
    case compute::BackendKind::Metal:
        return std::make_unique<MetalBackend>(
            std::filesystem::path{METALLIB_PATH});
    }
    throw std::invalid_argument(
        std::format("Backend {} not supported!", backend_name(kind)));
};

} // namespace compute
