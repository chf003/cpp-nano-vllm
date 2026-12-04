#include "scatter.hpp"
#include "compute/dtype.hpp"
#include <Metal/Metal.hpp>

namespace kernels {

void write_kv_cache(compute::MetalOpContext &ctx,
                    WriteKVCachePipelines &pipelines, BufferView keys,
                    BufferView values, BufferView slot_mapping,
                    BufferView layer_cache, u32 T, u32 H, u32 D, u32 B,
                    u32 block_dim_x, u32 block_dim_y) {
    // TODO: ensure block_dim non zero
    MTL::CommandBuffer *cmd = ctx.command_buffer();
    auto encoder = cmd->computeCommandEncoder();
    const u64 blocks_x = (u64(H) * D + block_dim_x - 1) / block_dim_x;
    const u64 blocks_y = (u64(T) + block_dim_y - 1) / block_dim_y;

    // launch kernel
    encoder->setComputePipelineState(&pipelines.write_kv_cache);
    encoder->setBuffer(keys.buffer, keys.byte_offset, 0);
    encoder->setBuffer(values.buffer, values.byte_offset, 1);
    encoder->setBuffer(slot_mapping.buffer, slot_mapping.byte_offset, 2);
    encoder->setBuffer(layer_cache.buffer, layer_cache.byte_offset, 3);
    encoder->setBytes(&T, sizeof(u32), 4);
    encoder->setBytes(&H, sizeof(u32), 5);
    encoder->setBytes(&D, sizeof(u32), 6);
    encoder->setBytes(&B, sizeof(u32), 7);
    encoder->dispatchThreadgroups(MTL::Size(blocks_x, blocks_y, 1),
                                  MTL::Size(block_dim_x, block_dim_y, 1));
    encoder->endEncoding();
}

} // namespace kernels
