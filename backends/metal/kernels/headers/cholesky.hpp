#pragma once

#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/MTLComputePipeline.hpp>
#include <cstdint>
namespace kernels {

// TODO: move to cpu kernels
void cpu_cholesky_decompose(const f32 *A, f32 *L, u32 N);
void cpu_cholesky(const f32 *A, const f32 *y, f32 *x, u32 N);

struct CholeskyPipelines {
    MTL::ComputePipelineState &l11;
    MTL::ComputePipelineState &l21;
    MTL::ComputePipelineState &update_a22;
    MTL::ComputePipelineState &forward_x1;
    MTL::ComputePipelineState &forward_update_y2;
    MTL::ComputePipelineState &backward_x2;
    MTL::ComputePipelineState &backward_update_y1;
};

// Metal kernels
// TODO: use buffer as input
void blocked_cholesky_decompose(compute::MetalOpContext &ctx,
                                CholeskyPipelines &pipelines, MTL::Buffer *A,
                                const u32 N, const u32 Tile);
void blocked_cholesky(compute::MetalOpContext &ctx,
                      CholeskyPipelines &pipelines,
                      MTL::Buffer *A, MTL::Buffer *y, MTL::Buffer *x,
                      const u32 N, const u32 Tile = 32);

} // namespace kernels
