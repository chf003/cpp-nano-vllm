#pragma once
#include "common.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct RMSNormPipelines {
    MTL::ComputePipelineState &rms_norm;
};

// compute rms normalization: x_i * rsqrt(mean(x²) + epsilon) * w_i
// X: [T:D]
// weight: [D]
// epsilon: default 1e-5
// 1 block per row
void rms_norm(compute::MetalOpContext &ctx, RMSNormPipelines &pipelines,
              BufferView x, BufferView weight, float epsilon, u32 T, u32 D,
              uint block_dim = 1024);

} // namespace kernels
