#pragma once

#include "cholesky.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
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

} // namespace kernels
