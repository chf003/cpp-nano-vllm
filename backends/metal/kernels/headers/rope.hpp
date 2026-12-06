#pragma once
#include "common.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>
#include <vector>

namespace kernels {

struct RoPEPipelines {
    MTL::ComputePipelineState &rope;
};

// Rotate contiguous FP32 x: [T, H, D] in place using weight: [D/2]
// and uint32 positions: [T]. For odd D, the last channel is unchanged.
// block_dim must be positive and within the pipeline's threadgroup limit.
void rope(compute::MetalOpContext &ctx, RoPEPipelines &pipelines, BufferView x,
          BufferView weight, BufferView positions, u32 T, u32 H, u32 D,
          u32 block_dim = 256);

struct ComputeRoPEWeightsPipelines {
    MTL::ComputePipelineState &compute_rope_weights;
};

// Fill FP32 weights: [D/2], where D is the full head dimension.
// Compute scale = -2.0 * log2(B) / D on the CPU before dispatch.
// block_dim must be positive and within the pipeline's threadgroup limit.
void compute_rope_weights(compute::MetalOpContext &ctx,
                          ComputeRoPEWeightsPipelines &pipelines,
                          BufferView weights, f32 B, u32 D,
                          u32 block_dim = 256);

std::vector<f32> compute_rope_weights_cpu(f32 B, u32 D);

} // namespace kernels
