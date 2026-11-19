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
        return std::make_unique<CPUBackend>(backend_spec);
    case compute::BackendKind::Metal:
        backend_spec.metallib_path = backend_spec.metallib_path.value_or(
            std::filesystem::path{METALLIB_PATH});
        return std::make_unique<MetalBackend>(backend_spec);
    }
    throw std::invalid_argument(
        std::format("Backend {} not supported!", backend_name(kind)));
};

} // namespace compute
