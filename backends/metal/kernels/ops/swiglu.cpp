#include "swiglu.hpp"
#include "common.hpp"
#include "gemm.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLResource.hpp>
#include <pthread.h>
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

// 1. gate/up project
// 2. silu_mul
// 3. down project
// X: [T, D]
// W1: [W_gate, W_up] = [2*I, D]
// intermediate Z: [T, 2*I]
// interemdiate Out: [T,I]
// W2: [W_down] = [D, I]
void swiglu(compute::MetalOpContext &ctx, SwiGLUPipelines &pipelines,
            BufferView X, BufferView W1, BufferView W2, uint T, uint D, uint I,
            u32 block_dim_x, u32 block_dim_y) {

    NS::SharedPtr<MTL::Buffer> Z = NS::TransferPtr(ctx.device()->newBuffer(
        u64(T) * 2 * I * sizeof(f32), MTL::StorageModeShared));
    NS::SharedPtr<MTL::Buffer> Out = NS::TransferPtr(ctx.device()->newBuffer(
        u64(T) * I * sizeof(f32), MTL::StorageModeShared));
    if (!Z || !Out) {
        throw std::runtime_error("failed to allocate buffer for swiglu");
    }

    // gate, up proj -> Z:[T, 2*I]
    mm_nt(ctx, pipelines.gemm_nt_pipelines, X, W1, Z.get(), T, D, 2 * I);

    // silu_mul -> Out:[T,I]
    // TODO: optimize block_dim_y if T is small
    silu_mul(ctx, pipelines.silu_mul_pipelines, Z.get(), Out.get(), T, I,
             block_dim_x, block_dim_y);

    // down proj -> write to X in place
    mm_nt(ctx, pipelines.gemm_nt_pipelines, Out.get(), W2, X, T, I, D);
}

} // namespace kernels
