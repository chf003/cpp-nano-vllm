#pragma once
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct GEMMTNPipelines {
    MTL::ComputePipelineState &mm_tn;
};

// A^T B
// A: K*M, B: K*N, Output: M*N
void mm_tn(MTL::CommandBuffer *cmd, GEMMTNPipelines &pipelines,
           const MTL::Buffer *A, const MTL::Buffer *B, MTL::Buffer *Output,
           const u32 M, const u32 K, const u32 N, const u32 Tile = 32);

struct GEMMT1dPipelines {
    MTL::ComputePipelineState &mm_t1d;
};

// X^T y
// X: K*M, y: K*1
void mm_t1d(MTL::CommandBuffer *cmd, GEMMT1dPipelines &pipelines,
            const MTL::Buffer *X, const MTL::Buffer *y, MTL::Buffer *Output,
            const u32 M, const u32 K, const u32 Tile = 32);

struct GEMMN1dBPipelines {
    MTL::ComputePipelineState &mm_n1d_b;
};

void mm_n1d_b(MTL::CommandBuffer *cmd, GEMMN1dBPipelines &pipelines,
              const MTL::Buffer *X, const MTL::Buffer *y, const MTL::Buffer *b,
              MTL::Buffer *Output, const u32 M, const u32 K,
              const f32 alpha = 1.0f, const f32 beta = 1.0f,
              const u32 Tile = 32);

struct GEMMQuadraticMMPipelines {
    MTL::ComputePipelineState &mm_quadratic;
    MTL::ComputePipelineState &vec_reduce_sum;
};

void mm_quadratic(compute::MetalOpContext &ctx,
                  GEMMQuadraticMMPipelines &pipelines, const MTL::Buffer *X,
                  const MTL::Buffer *y, MTL::Buffer *output, const u32 M,
                  const u32 Tile = 256);

} // namespace kernels
