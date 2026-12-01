#pragma once

#include "cholesky.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "conjugate_gradient.hpp"
#include <Metal/Metal.hpp>

namespace kernels {

struct OLSCholeskyPipelines {
    CholeskyPipelines &cholesky_pipelines;
    MTL::ComputePipelineState &mm_tn;
    MTL::ComputePipelineState &mm_t1d;
};

void cholesky_ols(compute::MetalOpContext &ctx,
                  OLSCholeskyPipelines &pipelines,
                  MTL::Buffer *X, MTL::Buffer *y, MTL::Buffer *x,
                  const u32 n_samples, const u32 n_features,
                  const u32 Tile = 32);

struct OLSConjugateGradientPipelines {
    ConjugateGradientLinearSystemPipelines &conjugate_gradient_pipelines;
    MTL::ComputePipelineState &mm_tn;
    MTL::ComputePipelineState &mm_t1d;
};

// Solve (X^T X)x = X^T y for full-column-rank, row-major X.
// x contains the initial guess and receives the solution.
// tolerance is the CG residual-norm stopping threshold.
void conjugate_gradient_ols(compute::MetalOpContext &ctx,
                            OLSConjugateGradientPipelines &pipelines,
                            MTL::Buffer *X, MTL::Buffer *y, MTL::Buffer *x,
                            const u32 n_samples, const u32 n_features,
                            const u32 Tile = 32,
                            const f32 tolerance = 1e-6f);

} // namespace kernels
