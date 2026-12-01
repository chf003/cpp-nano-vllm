#pragma once

#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct MatrixAddPipelines {
    MTL::ComputePipelineState &matrix_add;
};

// matrix add to output
void matrix_add(compute::MetalOpContext &ctx, MatrixAddPipelines &pipelines,
                MTL::Buffer *A, MTL::Buffer *B, MTL::Buffer *Output,
                const float alpha, const float beta, const u32 M, const u32 N,
                const u32 dim_y = 32, const u32 dim_x = 32);

struct MatrixUpdatePipelines {
    MTL::ComputePipelineState &matrix_update;
};

// inplace matrix add
void matrix_add_update(compute::MetalOpContext &ctx,
                       MatrixUpdatePipelines &pipelines, MTL::Buffer *A,
                       MTL::Buffer *B, const float alpha, const float beta,
                       const u32 M, const u32 N, const u32 dim_y = 32,
                       const u32 dim_x = 32);

struct VecDotProdPipelines {
    MTL::ComputePipelineState &blocked_dot_prod;
    MTL::ComputePipelineState &vec_reduce_sum;
};

// vector dot prod
void dot_prod(compute::MetalOpContext &ctx, VecDotProdPipelines &pipelines,
              MTL::Buffer *a, MTL::Buffer *b, MTL::Buffer *output, const u32 M,
              const u32 block_dim = 256);

struct VecSelfDotProdPipelines {
    MTL::ComputePipelineState &blocked_self_dot_prod;
    MTL::ComputePipelineState &vec_reduce_sum;
};

// vector self dot
void self_dot_prod(compute::MetalOpContext &ctx,
                   VecSelfDotProdPipelines &pipelines,
                   MTL::Buffer *a, MTL::Buffer *output, const u32 M,
                   const u32 block_dim = 256);

} // namespace kernels
