#pragma once
#include "compute/metal_backend.hpp"
#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>

namespace kernels {
void copyBuffer(compute::MetalOpContext &ctx, const MTL::Buffer *src,
                MTL::Buffer *dst, uint32_t size_bytes, uint32_t src_offset = 0,
                uint32_t dst_offset = 0);
}
