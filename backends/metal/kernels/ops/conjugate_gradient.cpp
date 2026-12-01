#include "conjugate_gradient.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "copy_buffer.hpp"
#include "gemm.hpp"
#include "matrix_ops.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLCommandBuffer.hpp>
#include <cmath>
#include <cstddef>
#include <numbers>

namespace kernels {

namespace {
f32 read_scalar(BufferView view) {
    const auto *bytes = static_cast<const std::byte *>(view.buffer->contents());
    return *reinterpret_cast<const f32 *>(bytes + view.byte_offset);
}
} // namespace

// r0 = b-Ax, p0 = r0
// rho = r0*r0
// suppose A symmatrix and positive definite
void initialize_cg(compute::MetalOpContext &ctx,
                   ConjugateGradientLinearSystemPipelines &pipelines,
                   BufferView A, BufferView x, BufferView b, BufferView r,
                   BufferView p, BufferView rho, const u32 M) {
    // r0 = b-Ax
    mm_n1d_b(ctx, pipelines.gemm_1d_b_pipelines, A, x, b, r, M, M, -1.0, 1.0);

    // p0 = r0
    copyBuffer(ctx, r, p, M * sizeof(f32));

    // rho = r0*r0
    self_dot_prod(ctx, pipelines.vec_self_dot_pipelines, r, rho, M);
}

// conjuaget gradient update step
// q = Ap
// alpha = rho/pq
// x' = x + alpha * p
// r' = r - alpha * q
// rho' = r' * r'
// beta = rho' / rho
// p' = r' + beta * p
void cg_step(compute::MetalOpContext &ctx,
             ConjugateGradientLinearSystemPipelines &pipelines, BufferView A,
             BufferView x, BufferView r, BufferView p, BufferView q,
             BufferView pq, BufferView rho, const u32 M) {
    // q = Ap
    mm_n1d(ctx, pipelines.gemm_n1d_pipelines, A, p, q, M, M);

    // alpha = rho/pq
    dot_prod(ctx, pipelines.vec_dot_pipelines, p, q, pq, M);
    // wait for cpu cync
    ctx.submit_and_wait("update p; compute q; compute alpha");
    const f32 rho_original = read_scalar(rho);
    const f32 alpha = rho_original / read_scalar(pq);

    // x' = x + alpha * p
    matrix_add_update(ctx, pipelines.matrix_add_update_pipelines, x, p, 1.0,
                      alpha, 1, M);

    // r' = r - alpha * q
    matrix_add_update(ctx, pipelines.matrix_add_update_pipelines, r, q, 1.0,
                      -alpha, 1, M);

    // rho' = r' * r'
    self_dot_prod(ctx, pipelines.vec_self_dot_pipelines, r, rho, M);
    ctx.submit_and_wait("update x; update r; compute rho");

    // beta = rho' / rho
    const f32 beta = read_scalar(rho) / rho_original;

    // p' = r' + beta * p
    matrix_add_update(ctx, pipelines.matrix_add_update_pipelines, p, r, beta,
                      1.0, 1, M);
    // explicitly wait since its a loop,
    // if break halfway, reusing the same cmd could cause issues
    ctx.submit_and_wait("compute beta; update p");
}

bool check_residual(BufferView rho, const f32 tolerance) {
    // get residual from rho
    const f32 residual = read_scalar(rho);
    if (std::sqrt(residual) < tolerance) {
        return true;
    }
    return false;
}

// entry point
void solve_linear_system_conjugate_gradient(
    compute::MetalOpContext &ctx,
    ConjugateGradientLinearSystemPipelines &pipelines, BufferView A,
    BufferView x, BufferView b, const u32 M, f32 tolerance) {
    // init r, p, q, rho, pq buffers
    // suppose input x already initialized
    NS::SharedPtr<MTL::Buffer> r = NS::TransferPtr(ctx.device()->newBuffer(
        M * sizeof(f32), MTL::ResourceStorageModeShared));
    NS::SharedPtr<MTL::Buffer> p = NS::TransferPtr(ctx.device()->newBuffer(
        M * sizeof(f32), MTL::ResourceStorageModeShared));
    NS::SharedPtr<MTL::Buffer> q = NS::TransferPtr(ctx.device()->newBuffer(
        M * sizeof(f32), MTL::ResourceStorageModeShared));
    NS::SharedPtr<MTL::Buffer> rho = NS::TransferPtr(ctx.device()->newBuffer(
        1 * sizeof(f32), MTL::ResourceStorageModeShared));
    NS::SharedPtr<MTL::Buffer> pq = NS::TransferPtr(ctx.device()->newBuffer(
        1 * sizeof(f32), MTL::ResourceStorageModeShared));

    initialize_cg(ctx, pipelines, A, x, b, r.get(), p.get(), rho.get(), M);
    // explicitly commit and wait cmd
    ctx.submit_and_wait("conjugate gradient initialization");

    // check if initial state already a solution
    if (check_residual(rho.get(), tolerance)) {
        // already solved
        return;
    }

    for (u32 i = 0; i < M; i++) {
        cg_step(ctx, pipelines, A, x, r.get(), p.get(), q.get(), pq.get(),
                rho.get(), M);

        // Direct check residual with r can have difficulty
        // recursively updated r can diverge from r = b-Ax, caused by rounding
        // error of f32
        // compute r directly from b-Ax for more accurate residual
        if (check_residual(rho.get(), tolerance)) {
            break;
        }
    }

    // result already written to x
    // TODO: recompute r = b-Ax, residual = r^T*r, compare with tolerance
    // TODO: Log that Iteration ended but tolerance not met
    // Conjugate gradient is asssured to find a solution in M steps
}

} // namespace kernels
