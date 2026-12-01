#pragma once
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct GemmTNPipelines {
    MTL::ComputePipelineState &mm_tn;
};

// A^T B
// A: K*M, B: K*N, Output: M*N
void mm_tn(compute::MetalOpContext &ctx, GemmTNPipelines &pipelines,
           const MTL::Buffer *A, const MTL::Buffer *B, MTL::Buffer *Output,
           const u32 M, const u32 K, const u32 N, const u32 Tile = 32);

struct GemmT1dPipelines {
    MTL::ComputePipelineState &mm_t1d;
};

// X^T y
// X: K*M, y: K*1
void mm_t1d(compute::MetalOpContext &ctx, GemmT1dPipelines &pipelines,
            const MTL::Buffer *X, const MTL::Buffer *y, MTL::Buffer *Output,
            const u32 M, const u32 K, const u32 Tile = 32);

struct GemmN1dPipelines {
    MTL::ComputePipelineState &mm_n1d;
};

// X y
// X: M*K, y: K*1
void mm_n1d(compute::MetalOpContext &ctx, GemmN1dPipelines &pipelines,
            const MTL::Buffer *X, const MTL::Buffer *y, MTL::Buffer *Output,
            const u32 M, const u32 K, const u32 Tile = 32);

struct GemmN1dBPipelines {
    MTL::ComputePipelineState &mm_n1d_b;
};

// X y + b
void mm_n1d_b(compute::MetalOpContext &ctx, GemmN1dBPipelines &pipelines,
              const MTL::Buffer *X, const MTL::Buffer *y, const MTL::Buffer *b,
              MTL::Buffer *Output, const u32 M, const u32 K,
              const f32 alpha = 1.0f, const f32 beta = 1.0f,
              const u32 Tile = 32);

struct GemmQuadraticMMPipelines {
    MTL::ComputePipelineState &mm_quadratic;
    MTL::ComputePipelineState &vec_reduce_sum;
};

// y^T X y
void mm_quadratic(compute::MetalOpContext &ctx,
                  GemmQuadraticMMPipelines &pipelines, const MTL::Buffer *X,
                  const MTL::Buffer *y, MTL::Buffer *output, const u32 M,
                  const u32 Tile = 256);

} // namespace kernels
