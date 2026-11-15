#include "compute/backend.hpp"
#include "compute/cpu_backend.hpp"
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace compute {

std::unique_ptr<Backend> create_backend(BackendKind kind) {
    switch (kind) {
    case compute::BackendKind::CPU:
        return std::make_unique<CPUBackend>();
    case compute::BackendKind::Metal:
        return std::make_unique<CPUBackend>();
    }
    throw std::invalid_argument(
        std::format("Backend {} not supported!", backend_name(kind)));
};

} // namespace compute
