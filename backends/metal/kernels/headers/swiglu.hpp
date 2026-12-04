#pragma once
#include "common.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "gemm.hpp"
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct SiluMulPipelines {
    MTL::ComputePipelineState &silu_mul;
};

// silu_mul
// input Z: [T, 2*I], gated and up projected intermediate result
// output X: [T, I]
// X[y, x] = g/(1+e^-g) * u
void silu_mul(compute::MetalOpContext &ctx, SiluMulPipelines &pipelines,
              BufferView Z, BufferView X, u32 T, u32 I, u32 block_dim_x = 32,
              u32 block_dim_y = 32);

struct SwiGLUPipelines {
    GemmNTPipelines &gemm_nt_pipelines;
    SiluMulPipelines &silu_mul_pipelines;
};

void swiglu(compute::MetalOpContext &ctx, SwiGLUPipelines &pipelines,
            BufferView X, BufferView W1, BufferView W2, uint T, uint D, uint I,
            u32 block_dim_x = 32, u32 block_dim_y = 32);

} // namespace kernels
