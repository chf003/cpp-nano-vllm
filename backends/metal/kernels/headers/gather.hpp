#pragma once
#include "common.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct EmbedPipelines {
    MTL::ComputePipelineState &embed;
};

void embed(compute::MetalOpContext &ctx, EmbedPipelines &pipelines,
           BufferView token_ids, BufferView weights, BufferView output, u32 N,
           u32 D, u32 n, u32 block_dim_x = 32, u32 block_dim_y = 32);

} // namespace kernels
