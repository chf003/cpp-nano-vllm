#pragma once
#include "common.hpp"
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
           BufferView A, BufferView B, BufferView Output, const u32 M,
           const u32 K, const u32 N, const u32 Tile = 32);

struct GemmNTPipelines {
    MTL::ComputePipelineState &mm_nt;
};

// A B^T
// A: M*K, B: N*K, Output: M*N
void mm_nt(compute::MetalOpContext &ctx, GemmNTPipelines &pipelines,
           BufferView A, BufferView B, BufferView Output, const u32 M,
           const u32 K, const u32 N, const u32 Tile = 32);

struct GemmNNPipelines {
    MTL::ComputePipelineState &mm_nn;
};

// A B
// A: M*K, B: K*N, Output: M*N
void mm_nn(compute::MetalOpContext &ctx, GemmNNPipelines &pipelines,
           BufferView A, BufferView B, BufferView Output, const u32 M,
           const u32 K, const u32 N, const u32 Tile = 32);

struct GemmT1dPipelines {
    MTL::ComputePipelineState &mm_t1d;
};

// X^T y
// X: K*M, y: K*1
void mm_t1d(compute::MetalOpContext &ctx, GemmT1dPipelines &pipelines,
            BufferView X, BufferView y, BufferView Output, const u32 M,
            const u32 K, const u32 Tile = 32);

struct GemmN1dPipelines {
    MTL::ComputePipelineState &mm_n1d;
};

// X y
// X: M*K, y: K*1
void mm_n1d(compute::MetalOpContext &ctx, GemmN1dPipelines &pipelines,
            BufferView X, BufferView y, BufferView Output, const u32 M,
            const u32 K, const u32 Tile = 32);

struct GemmN1dBPipelines {
    MTL::ComputePipelineState &mm_n1d_b;
};

// X y + b
void mm_n1d_b(compute::MetalOpContext &ctx, GemmN1dBPipelines &pipelines,
              BufferView X, BufferView y, BufferView b, BufferView Output,
              const u32 M, const u32 K, const f32 alpha = 1.0f,
              const f32 beta = 1.0f, const u32 Tile = 32);

struct GemmQuadraticMMPipelines {
    MTL::ComputePipelineState &mm_quadratic;
    MTL::ComputePipelineState &vec_reduce_sum;
};

// y^T X y
void mm_quadratic(compute::MetalOpContext &ctx,
                  GemmQuadraticMMPipelines &pipelines, BufferView X,
                  BufferView y, BufferView output, const u32 M,
                  const u32 Tile = 256);

} // namespace kernels
