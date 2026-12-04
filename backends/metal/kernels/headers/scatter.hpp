#pragma once
#include "common.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct WriteKVCachePipelines {
    MTL::ComputePipelineState &write_kv_cache;
};

// kernel to write kv cache
// keys: [T, H, D]
// values: [T, H, D]
// slot_mapping: [T]
// layer_cache: [num_blocks, 2, B, H, D]
// T: batch size, token ids
// H: num_heads, D: head dimension
// B: tokens per block
void write_kv_cache(compute::MetalOpContext &ctx,
                    WriteKVCachePipelines &pipelines, BufferView keys,
                    BufferView values, BufferView slot_mapping,
                    BufferView layer_cache, u32 T, u32 H, u32 D, u32 B,
                    u32 block_dim_x = 32, u32 block_dim_y = 32);

} // namespace kernels
