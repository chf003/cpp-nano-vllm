#include "norm.hpp"

namespace kernels {

void rms_norm(compute::MetalOpContext &ctx, RMSNormPipelines &pipelines,
              BufferView x, BufferView weight, float epsilon, u32 T, u32 D,
              uint block_dim) {
    // TODO: ensure block_dim non zero
    MTL::CommandBuffer *cmd = ctx.command_buffer();
    auto encoder = cmd->computeCommandEncoder();
    const auto shared_bytes = ((block_dim * sizeof(f32) + 15) / 16) * 16;

    encoder->setComputePipelineState(&pipelines.rms_norm);
    encoder->setBuffer(x.buffer, x.byte_offset, 0);
    encoder->setBuffer(weight.buffer, weight.byte_offset, 1);
    encoder->setBytes(&epsilon, sizeof(f32), 2);
    encoder->setBytes(&T, sizeof(u32), 3);
    encoder->setBytes(&D, sizeof(u32), 4);
    encoder->setThreadgroupMemoryLength(shared_bytes, 0);
    encoder->dispatchThreadgroups(MTL::Size(T, 1, 1),
                                  MTL::Size(block_dim, 1, 1));
    encoder->endEncoding();
}

} // namespace kernels
