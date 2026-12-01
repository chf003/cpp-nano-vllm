#include "ols.hpp"
#include "cholesky.hpp"
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLResource.hpp>

namespace kernels {

void cholesky_ols(compute::MetalOpContext &ctx,
                  OLSCholeskyPipelines &pipelines,
                  MTL::Buffer *X, MTL::Buffer *y, MTL::Buffer *x,
                  const u32 n_samples, const u32 n_features, const u32 Tile) {
    auto *cmd = ctx.command_buffer();
    // A=X^T X
    MTL::Buffer *A = ctx.device()->newBuffer(
        n_features * n_features * sizeof(f32), MTL::ResourceStorageModeShared);
    MTL::Buffer *b = ctx.device()->newBuffer(n_features * sizeof(f32),
                                            MTL::ResourceStorageModeShared);
    // TODO move to mm op
    {
        // launch A = X^T X mm kernel
        auto *encoder = cmd->computeCommandEncoder();
        u32 blockDim = (n_features + Tile - 1) / Tile;
        encoder->setComputePipelineState(&pipelines.mm_tn);
        encoder->setBuffer(X, 0, 0);
        encoder->setBuffer(X, 0, 1);
        encoder->setBuffer(A, 0, 2);
        encoder->setBytes(&n_features, sizeof(u32), 3);
        encoder->setBytes(&n_samples, sizeof(u32), 4);
        encoder->setBytes(&n_features, sizeof(u32), 5);
        encoder->setBytes(&Tile, sizeof(u32), 6);
        encoder->setThreadgroupMemoryLength(Tile * Tile * sizeof(f32), 0);
        encoder->setThreadgroupMemoryLength(Tile * Tile * sizeof(f32), 1);
        encoder->dispatchThreadgroups(MTL::Size(blockDim, blockDim, 1),
                                      MTL::Size(Tile, Tile, 1));
        encoder->endEncoding();
    }

    {
        // launch b = X^Ty
        auto *encoder = cmd->computeCommandEncoder();
        uint temp_tile = 256;
        u32 blockDim = (n_features + temp_tile - 1) / temp_tile;
        encoder->setComputePipelineState(&pipelines.mm_t1d);
        encoder->setBuffer(X, 0, 0);
        encoder->setBuffer(y, 0, 1);
        encoder->setBuffer(b, 0, 2);
        encoder->setBytes(&n_features, sizeof(u32), 3);
        encoder->setBytes(&n_samples, sizeof(u32), 4);
        encoder->setBytes(&temp_tile, sizeof(u32), 5);
        encoder->setThreadgroupMemoryLength(temp_tile * sizeof(f32), 0);
        encoder->dispatchThreadgroups(MTL::Size(blockDim, 1, 1),
                                      MTL::Size(temp_tile, 1, 1));
        encoder->endEncoding();
    }

    // call cholesky op
    blocked_cholesky(ctx, pipelines.cholesky_pipelines, A, b, x, n_features,
                     Tile);

    A->release();
    b->release();
}

} // namespace kernels
