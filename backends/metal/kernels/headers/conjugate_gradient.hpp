#pragma once
#include "compute/dtype.hpp"
#include "gemm.hpp"
#include "matrix_ops.hpp"
#include <Metal/MTLBuffer.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct ConjugateGradientLinearSystemPipelines {
    // alpha*Ax + beta*b
    GemmN1dBPipelines &gemm_1d_b_pipelines;
    // A^Tx
    GemmT1dPipelines &gemm_t1d_pipelines;
    // Ax
    GemmN1dPipelines &gemm_n1d_pipelines;
    // x^Tx
    VecSelfDotProdPipelines &vec_self_dot_pipelines;
    // x^Ty
    VecDotProdPipelines &vec_dot_pipelines;
    // x = alpha*x+beta*y
    MatrixUpdatePipelines &matrix_add_update_pipelines;
};

void solve_linear_system_conjugate_gradient(
    compute::MetalOpContext &ctx,
    ConjugateGradientLinearSystemPipelines &pipelines, const MTL::Buffer *A,
    MTL::Buffer *x, const MTL::Buffer *b, const u32 M,
    const f32 threshold = 1e-6);

} // namespace kernels
