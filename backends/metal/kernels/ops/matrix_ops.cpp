#include "matrix_ops.hpp"
#include "compute/dtype.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

void matrix_add(compute::MetalOpContext &ctx, MatrixAddPipelines &pipelines,
                BufferView A, BufferView B, BufferView Output, const f32 alpha,
                const f32 beta, const u32 M, const u32 N, const u32 dim_y,
                const u32 dim_x) {
    auto *cmd = ctx.command_buffer();
    // TODO: check dimy, dimx valid
    auto *encoder = cmd->computeCommandEncoder();
    u32 grid_dim_x = (N + dim_x - 1) / dim_x;
    u32 grid_dim_y = (M + dim_y - 1) / dim_y;
    encoder->setComputePipelineState(&pipelines.matrix_add);
    encoder->setBuffer(A.buffer, A.byte_offset, 0);
    encoder->setBuffer(B.buffer, B.byte_offset, 1);
    encoder->setBuffer(Output.buffer, Output.byte_offset, 2);
    encoder->setBytes(&alpha, sizeof(f32), 3);
    encoder->setBytes(&beta, sizeof(f32), 4);
    encoder->setBytes(&M, sizeof(u32), 5);
    encoder->setBytes(&N, sizeof(u32), 6);
    encoder->dispatchThreadgroups(MTL::Size(grid_dim_x, grid_dim_y, 1),
                                  MTL::Size(dim_x, dim_y, 1));
    encoder->endEncoding();
}

void matrix_add_update(compute::MetalOpContext &ctx,
                       MatrixUpdatePipelines &pipelines, BufferView A,
                       BufferView B, const float alpha, const float beta,
                       const u32 M, const u32 N, const u32 dim_y,
                       const u32 dim_x) {
    auto *cmd = ctx.command_buffer();
    // TODO: check dimy, dimx valid
    auto *encoder = cmd->computeCommandEncoder();
    u32 grid_dim_x = (N + dim_x - 1) / dim_x;
    u32 grid_dim_y = (M + dim_y - 1) / dim_y;
    encoder->setComputePipelineState(&pipelines.matrix_update);
    encoder->setBuffer(A.buffer, A.byte_offset, 0);
    encoder->setBuffer(B.buffer, B.byte_offset, 1);
    encoder->setBytes(&alpha, sizeof(f32), 2);
    encoder->setBytes(&beta, sizeof(f32), 3);
    encoder->setBytes(&M, sizeof(u32), 4);
    encoder->setBytes(&N, sizeof(u32), 5);
    encoder->dispatchThreadgroups(MTL::Size(grid_dim_x, grid_dim_y, 1),
                                  MTL::Size(dim_x, dim_y, 1));
    encoder->endEncoding();
}

void dot_prod(compute::MetalOpContext &ctx, VecDotProdPipelines &pipelines,
              BufferView a, BufferView b, BufferView output, const u32 M,
              const u32 block_dim) {
    auto *cmd = ctx.command_buffer();
    // TODO: check block_dim valid

    // Metal requires threadgroup memory lengths to be multiples of 16 bytes.
    const auto shared_bytes = ((block_dim * sizeof(f32) + 15) / 16) * 16;

    // intermediate buffer
    u32 blockPerGrid = (M + block_dim - 1) / block_dim;
    MTL::Buffer *intermediate = ctx.device()->newBuffer(
        blockPerGrid * sizeof(f32), MTL::ResourceStorageModeShared);

    {
        // blocked dot prod -> intermediate
        auto *encoder = cmd->computeCommandEncoder();
        encoder->setComputePipelineState(&pipelines.blocked_dot_prod);
        encoder->setBuffer(a.buffer, a.byte_offset, 0);
        encoder->setBuffer(b.buffer, b.byte_offset, 1);
        encoder->setBuffer(intermediate, 0, 2);
        encoder->setBytes(&M, sizeof(u32), 3);
        encoder->setThreadgroupMemoryLength(shared_bytes, 0);
        encoder->dispatchThreadgroups(MTL::Size(blockPerGrid, 1, 1),
                                      MTL::Size(block_dim, 1, 1));
        encoder->endEncoding();
    }

    {
        // reduce sum over intermediate
        // 1 block
        // suppose output is buffer with (1) shape
        auto *encoder = cmd->computeCommandEncoder();
        encoder->setComputePipelineState(&pipelines.vec_reduce_sum);
        encoder->setBuffer(intermediate, 0, 0);
        encoder->setBuffer(output.buffer, output.byte_offset, 1);
        encoder->setBytes(&blockPerGrid, sizeof(u32), 2);
        encoder->setThreadgroupMemoryLength(shared_bytes, 0);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                      MTL::Size(block_dim, 1, 1));
        encoder->endEncoding();
    }

    intermediate->release();
}

void self_dot_prod(compute::MetalOpContext &ctx,
                   VecSelfDotProdPipelines &pipelines, BufferView a,
                   BufferView output, const u32 M, const u32 block_dim) {
    auto *cmd = ctx.command_buffer();
    // TODO: check block_dim valid

    // Metal requires threadgroup memory lengths to be multiples of 16 bytes.
    const auto shared_bytes = ((block_dim * sizeof(f32) + 15) / 16) * 16;

    // intermediate buffer
    u32 blockPerGrid = (M + block_dim - 1) / block_dim;
    MTL::Buffer *intermediate = ctx.device()->newBuffer(
        blockPerGrid * sizeof(f32), MTL::ResourceStorageModeShared);

    {
        // blocked dot prod -> intermediate
        auto *encoder = cmd->computeCommandEncoder();
        encoder->setComputePipelineState(&pipelines.blocked_self_dot_prod);
        encoder->setBuffer(a.buffer, a.byte_offset, 0);
        encoder->setBuffer(intermediate, 0, 1);
        encoder->setBytes(&M, sizeof(u32), 2);
        encoder->setThreadgroupMemoryLength(shared_bytes, 0);
        encoder->dispatchThreadgroups(MTL::Size(blockPerGrid, 1, 1),
                                      MTL::Size(block_dim, 1, 1));
        encoder->endEncoding();
    }

    {
        // reduce sum over intermediate
        // 1 block
        // suppose output is buffer with (1) shape
        auto *encoder = cmd->computeCommandEncoder();
        encoder->setComputePipelineState(&pipelines.vec_reduce_sum);
        encoder->setBuffer(intermediate, 0, 0);
        encoder->setBuffer(output.buffer, output.byte_offset, 1);
        encoder->setBytes(&blockPerGrid, sizeof(u32), 2);
        encoder->setThreadgroupMemoryLength(shared_bytes, 0);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                      MTL::Size(block_dim, 1, 1));
        encoder->endEncoding();
    }

    intermediate->release();
}

void vec_blocked_argmax(compute::MetalOpContext &ctx,
                        VecBlockedArgmax &pipelines, BufferView a,
                        BufferView output, const u32 M, const u32 block_dim) {
    auto *cmd = ctx.command_buffer();
    // TODO: check block_dim valid

    // both f32, u32 share the same byte length
    const auto shared_bytes = ((block_dim * sizeof(f32) + 15) / 16) * 16;

    u32 blockPerGrid = (M + block_dim - 1) / block_dim;
    NS::SharedPtr<MTL::Buffer> intermediate =
        NS::TransferPtr(ctx.device()->newBuffer(
            blockPerGrid * sizeof(f32), MTL::ResourceStorageModeShared));

    {
        // blocked arg max -> intermediate
        auto *encoder = cmd->computeCommandEncoder();
        encoder->setComputePipelineState(&pipelines.vec_blocked_argmax);
        encoder->setBuffer(a.buffer, a.byte_offset, 0);
        encoder->setBuffer(intermediate.get(), 0, 1);
        encoder->setBytes(&M, sizeof(u32), 2);
        encoder->setThreadgroupMemoryLength(shared_bytes, 0);
        encoder->setThreadgroupMemoryLength(shared_bytes, 1);
        encoder->dispatchThreadgroups(MTL::Size(blockPerGrid, 1, 1),
                                      MTL::Size(block_dim, 1, 1));
        encoder->endEncoding();
    }

    {
        // reduce argmax over intermediate
        // 1 block
        // suppose output is buffer with (1) shape
        auto *encoder = cmd->computeCommandEncoder();
        encoder->setComputePipelineState(&pipelines.vec_reduce_blocked_arg_max);
        encoder->setBuffer(a.buffer, a.byte_offset, 0);
        encoder->setBuffer(intermediate.get(), 0, 1);
        encoder->setBuffer(output.buffer, output.byte_offset, 2);
        encoder->setBytes(&blockPerGrid, sizeof(u32), 3);
        encoder->setThreadgroupMemoryLength(shared_bytes, 0);
        encoder->setThreadgroupMemoryLength(shared_bytes, 1);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                      MTL::Size(block_dim, 1, 1));
        encoder->endEncoding();
    }
}

} // namespace kernels
