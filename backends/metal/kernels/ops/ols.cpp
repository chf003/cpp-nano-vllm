#include "ols.hpp"
#include "cholesky.hpp"
#include "conjugate_gradient.hpp"
#include "gemm.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLResource.hpp>
#include <cstddef>
#include <stdexcept>

namespace kernels {

void cholesky_ols(compute::MetalOpContext &ctx, OLSCholeskyPipelines &pipelines,
                  BufferView X, BufferView y, BufferView x, const u32 n_samples,
                  const u32 n_features, const u32 Tile) {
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
        encoder->setBuffer(X.buffer, X.byte_offset, 0);
        encoder->setBuffer(X.buffer, X.byte_offset, 1);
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
        encoder->setBuffer(X.buffer, X.byte_offset, 0);
        encoder->setBuffer(y.buffer, y.byte_offset, 1);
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

void conjugate_gradient_ols(compute::MetalOpContext &ctx,
                            OLSConjugateGradientPipelines &pipelines,
                            BufferView X, BufferView y, BufferView x,
                            const u32 n_samples, const u32 n_features,
                            const u32 Tile, const f32 tolerance) {
    auto A = NS::TransferPtr(ctx.device()->newBuffer(
        std::size_t(n_features) * n_features * sizeof(f32),
        MTL::ResourceStorageModeShared));
    auto b = NS::TransferPtr(ctx.device()->newBuffer(
        n_features * sizeof(f32), MTL::ResourceStorageModeShared));
    if (!A || !b)
        throw std::runtime_error("Metal buffer allocation failed");

    GemmTNPipelines gemm_tn_pipelines{pipelines.mm_tn};
    GemmT1dPipelines gemm_t1d_pipelines{pipelines.mm_t1d};
    // Form the normal equations (X^T X)x = X^T y.
    mm_tn(ctx, gemm_tn_pipelines, X, X, A.get(), n_features, n_samples,
          n_features, Tile);
    mm_t1d(ctx, gemm_t1d_pipelines, X, y, b.get(), n_features, n_samples, 256);
    solve_linear_system_conjugate_gradient(
        ctx, pipelines.conjugate_gradient_pipelines, A.get(), x, b.get(),
        n_features, tolerance);
}

} // namespace kernels
