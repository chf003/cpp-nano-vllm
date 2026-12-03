#include "swiglu.hpp"
#include <stdexcept>

namespace kernels {

void silu_mul(compute::MetalOpContext &ctx, SiluMulPipelines &pipelines,
              BufferView Z, BufferView X, u32 T, u32 I, u32 block_dim_x,
              u32 block_dim_y) {
    // TODO validate block dim
    auto *cmd = ctx.command_buffer();

    u32 num_blocks_x = (I + block_dim_x - 1) / block_dim_x;
    u32 num_blocks_y = (T + block_dim_y - 1) / block_dim_y;

    auto *encoder = cmd->computeCommandEncoder();
    encoder->setComputePipelineState(&pipelines.silu_mul);
    encoder->setBuffer(Z.buffer, Z.byte_offset, 0);
    encoder->setBuffer(X.buffer, X.byte_offset, 1);
    encoder->setBytes(&T, sizeof(u32), 2);
    encoder->setBytes(&I, sizeof(u32), 3);
    encoder->dispatchThreadgroups(MTL::Size(num_blocks_x, num_blocks_y, 1),
                                  MTL::Size(block_dim_x, block_dim_y, 1));
    encoder->endEncoding();
}

} // namespace kernels
