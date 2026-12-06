#include "rope.hpp"
#include <cmath>
#include <vector>

namespace kernels {

void rope(compute::MetalOpContext &ctx, RoPEPipelines &pipelines, BufferView x,
          BufferView weight, BufferView positions, u32 T, u32 H, u32 D,
          u32 block_dim) {
    MTL::CommandBuffer *cmd = ctx.command_buffer();
    auto encoder = cmd->computeCommandEncoder();

    encoder->setComputePipelineState(&pipelines.rope);
    encoder->setBuffer(x.buffer, x.byte_offset, 0);
    encoder->setBuffer(weight.buffer, weight.byte_offset, 1);
    encoder->setBuffer(positions.buffer, positions.byte_offset, 2);
    encoder->setBytes(&H, sizeof(u32), 3);
    encoder->setBytes(&D, sizeof(u32), 4);
    encoder->dispatchThreadgroups(MTL::Size(T, 1, 1),
                                  MTL::Size(block_dim, 1, 1));
    encoder->endEncoding();
}

void compute_rope_weights(compute::MetalOpContext &ctx,
                          ComputeRoPEWeightsPipelines &pipelines,
                          BufferView weights, f32 B, u32 D, u32 block_dim) {
    const f32 scale = f32(-2.0 * std::log2(double(B)) / double(D));
    MTL::CommandBuffer *cmd = ctx.command_buffer();
    auto encoder = cmd->computeCommandEncoder();

    encoder->setComputePipelineState(&pipelines.compute_rope_weights);
    encoder->setBuffer(weights.buffer, weights.byte_offset, 0);
    encoder->setBytes(&scale, sizeof(f32), 1);
    encoder->setBytes(&D, sizeof(u32), 2);
    encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                  MTL::Size(block_dim, 1, 1));
    encoder->endEncoding();
}

std::vector<f32> compute_rope_weights_cpu(f32 B, u32 D) {
    std::vector<f32> weight_rope = std::vector<f32>(D / 2);
    double scale = -2.0 * log2(double(B)) / double(D);
    for (uint idx = 0; idx < D / 2; idx++) {
        weight_rope[idx] = exp2(idx * scale);
    }
    return std::move(weight_rope);
}

} // namespace kernels
