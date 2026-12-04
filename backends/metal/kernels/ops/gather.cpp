#include "gather.hpp"
#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/MTLTypes.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

void embed(compute::MetalOpContext &ctx, EmbedPipelines &pipelines,
           BufferView token_ids, BufferView weights, BufferView output, u32 N,
           u32 D, u32 n, u32 block_dim_x, u32 block_dim_y) {
    // TODO: ensure block_dim non zero
    MTL::CommandBuffer *cmd = ctx.command_buffer();
    auto encoder = cmd->computeCommandEncoder();
    u32 blocks_x = (D + block_dim_x - 1) / block_dim_x;
    u32 blocks_y = (n + block_dim_y - 1) / block_dim_y;

    // launch kernel
    encoder->setComputePipelineState(&pipelines.embed);
    encoder->setBuffer(token_ids.buffer, token_ids.byte_offset, 0);
    encoder->setBuffer(weights.buffer, weights.byte_offset, 1);
    encoder->setBuffer(output.buffer, output.byte_offset, 2);
    encoder->setBytes(&N, sizeof(u32), 3);
    encoder->setBytes(&D, sizeof(u32), 4);
    encoder->setBytes(&n, sizeof(u32), 5);
    encoder->dispatchThreadgroups(MTL::Size(blocks_x, blocks_y, 1),
                                  MTL::Size(block_dim_x, block_dim_y, 1));
    encoder->endEncoding();
}

} // namespace kernels
