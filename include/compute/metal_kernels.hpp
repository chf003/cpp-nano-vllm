#include "compute/dtype.hpp"
#include <string_view>

inline std::string metal_kernel_router(compute::DType dtype,
                                       std::string_view kernel_base_name) {
    std::string kernel_name = std::string{kernel_base_name} + "_" +
                              std::string{compute::dtype_name(dtype)};
    return kernel_name;
}
