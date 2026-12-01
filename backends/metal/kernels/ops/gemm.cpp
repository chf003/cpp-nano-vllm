#include "gemm.hpp"
#include "compute/dtype.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

void mm_tn(compute::MetalOpContext &ctx, GemmTNPipelines &pipelines,
           const MTL::Buffer *A, const MTL::Buffer *B, MTL::Buffer *Output,
           const u32 M, const u32 K, const u32 N, const u32 Tile) {
    auto *cmd = ctx.command_buffer();
    auto *encoder = cmd->computeCommandEncoder();
    const u32 block_per_grid_x = (N + Tile - 1) / Tile;
    const u32 block_per_grid_y = (M + Tile - 1) / Tile;
    const auto shared_bytes = ((Tile * Tile * sizeof(f32) + 15) / 16) * 16;

    encoder->setComputePipelineState(&pipelines.mm_tn);
    encoder->setBuffer(A, 0, 0);
    encoder->setBuffer(B, 0, 1);
    encoder->setBuffer(Output, 0, 2);
    encoder->setBytes(&M, sizeof(u32), 3);
    encoder->setBytes(&K, sizeof(u32), 4);
    encoder->setBytes(&N, sizeof(u32), 5);
    encoder->setBytes(&Tile, sizeof(u32), 6);
    encoder->setThreadgroupMemoryLength(shared_bytes, 0);
    encoder->setThreadgroupMemoryLength(shared_bytes, 1);
    encoder->dispatchThreadgroups(
        MTL::Size(block_per_grid_x, block_per_grid_y, 1),
        MTL::Size(Tile, Tile, 1));
    encoder->endEncoding();
}

void mm_t1d(compute::MetalOpContext &ctx, GemmT1dPipelines &pipelines,
            const MTL::Buffer *X, const MTL::Buffer *y, MTL::Buffer *Output,
            const u32 M, const u32 K, const u32 Tile) {
    auto *cmd = ctx.command_buffer();
    auto *encoder = cmd->computeCommandEncoder();
    const u32 block_per_grid = (M + Tile - 1) / Tile;
    const auto shared_bytes = ((Tile * sizeof(f32) + 15) / 16) * 16;

    encoder->setComputePipelineState(&pipelines.mm_t1d);
    encoder->setBuffer(X, 0, 0);
    encoder->setBuffer(y, 0, 1);
    encoder->setBuffer(Output, 0, 2);
    encoder->setBytes(&M, sizeof(u32), 3);
    encoder->setBytes(&K, sizeof(u32), 4);
    encoder->setBytes(&Tile, sizeof(u32), 5);
    encoder->setThreadgroupMemoryLength(shared_bytes, 0);
    encoder->dispatchThreadgroups(MTL::Size(block_per_grid, 1, 1),
                                  MTL::Size(Tile, 1, 1));
    encoder->endEncoding();
}

void mm_n1d(compute::MetalOpContext &ctx, GemmN1dPipelines &pipelines,
            const MTL::Buffer *X, const MTL::Buffer *y, MTL::Buffer *Output,
            const u32 M, const u32 K, const u32 Tile) {
    auto *cmd = ctx.command_buffer();
    auto *encoder = cmd->computeCommandEncoder();
    const u32 block_per_grid = (M + Tile - 1) / Tile;
    const auto shared_bytes = ((Tile * sizeof(f32) + 15) / 16) * 16;

    encoder->setComputePipelineState(&pipelines.mm_n1d);
    encoder->setBuffer(X, 0, 0);
    encoder->setBuffer(y, 0, 1);
    encoder->setBuffer(Output, 0, 2);
    encoder->setBytes(&M, sizeof(u32), 3);
    encoder->setBytes(&K, sizeof(u32), 4);
    encoder->setBytes(&Tile, sizeof(u32), 5);
    encoder->setThreadgroupMemoryLength(shared_bytes, 0);
    encoder->dispatchThreadgroups(MTL::Size(block_per_grid, 1, 1),
                                  MTL::Size(Tile, 1, 1));
    encoder->endEncoding();
}

void mm_n1d_b(compute::MetalOpContext &ctx, GemmN1dBPipelines &pipelines,
              const MTL::Buffer *X, const MTL::Buffer *y, const MTL::Buffer *b,
              MTL::Buffer *Output, const u32 M, const u32 K, const f32 alpha,
              const f32 beta, const u32 Tile) {
    auto *cmd = ctx.command_buffer();
    auto *encoder = cmd->computeCommandEncoder();
    const u32 block_per_grid = (M + Tile - 1) / Tile;
    const auto shared_bytes = ((Tile * sizeof(f32) + 15) / 16) * 16;

    encoder->setComputePipelineState(&pipelines.mm_n1d_b);
    encoder->setBuffer(X, 0, 0);
    encoder->setBuffer(y, 0, 1);
    encoder->setBuffer(b, 0, 2);
    encoder->setBuffer(Output, 0, 3);
    encoder->setBytes(&M, sizeof(u32), 4);
    encoder->setBytes(&K, sizeof(u32), 5);
    encoder->setBytes(&alpha, sizeof(f32), 6);
    encoder->setBytes(&beta, sizeof(f32), 7);
    encoder->setBytes(&Tile, sizeof(u32), 8);
    encoder->setThreadgroupMemoryLength(shared_bytes, 0);
    encoder->dispatchThreadgroups(MTL::Size(block_per_grid, 1, 1),
                                  MTL::Size(Tile, 1, 1));
    encoder->endEncoding();
}

void mm_quadratic(compute::MetalOpContext &ctx,
                  GemmQuadraticMMPipelines &pipelines, const MTL::Buffer *X,
                  const MTL::Buffer *y, MTL::Buffer *output, const u32 M,
                  const u32 Tile) {
    MTL::CommandBuffer *cmd = ctx.command_buffer();
    const u32 block_per_grid = (M + Tile - 1) / Tile;
    const auto shared_bytes = ((Tile * sizeof(f32) + 15) / 16) * 16;

    // create intermediate buffer
    NS::SharedPtr<MTL::Buffer> intermediate =
        NS::TransferPtr(ctx.device()->newBuffer(
            block_per_grid * sizeof(f32), MTL::ResourceStorageModeShared));
    {

        auto *encoder = cmd->computeCommandEncoder();
        encoder->setComputePipelineState(&pipelines.mm_quadratic);
        encoder->setBuffer(X, 0, 0);
        encoder->setBuffer(y, 0, 1);
        encoder->setBuffer(intermediate.get(), 0, 2);
        encoder->setBytes(&M, sizeof(u32), 3);
        encoder->setBytes(&Tile, sizeof(u32), 4);
        encoder->setThreadgroupMemoryLength(shared_bytes, 0);
        encoder->dispatchThreadgroups(MTL::Size(block_per_grid, 1, 1),
                                      MTL::Size(Tile, 1, 1));
        encoder->endEncoding();
    }

    // reduce sum the intermediate
    {
        auto *encoder = cmd->computeCommandEncoder();
        encoder->setComputePipelineState(&pipelines.vec_reduce_sum);
        encoder->setBuffer(intermediate.get(), 0, 0);
        encoder->setBuffer(output, 0, 1);
        encoder->setBytes(&block_per_grid, sizeof(u32), 2);
        encoder->setThreadgroupMemoryLength(shared_bytes, 0);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                      MTL::Size(Tile, 1, 1));
        encoder->endEncoding();
    }
}

} // namespace kernels
