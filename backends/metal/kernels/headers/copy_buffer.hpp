#pragma once
#include "common.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>

namespace kernels {
void copyBuffer(compute::MetalOpContext &ctx, BufferView src, BufferView dst,
                size_t size_bytes);
}
