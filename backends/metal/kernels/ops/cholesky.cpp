#include "cholesky.hpp"
#include "compute/backend.hpp"
#include "copy_buffer.hpp"
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLTypes.hpp>
#include <Metal/Metal.hpp>
#include <cmath>
#include <cstddef>
#include <mach/mach_types.h>
#include <stdexcept>
#include <vector>

namespace kernels {

void cpu_cholesky_decompose(const f32 *A, f32 *L, u32 N) {
    // compute column by column
    // l00 -> li0,
    // l11 -> li1,
    // ...
    // lii -> lji, j>i
    // suppose L lower triangular
    // suppose upper triangular of L is initialized to 0

    for (u32 col = 0; col < N; col++) {
        // L[col, col]
        // sum(L[col,i]^2) = A[col,col], i<col
        f32 acc = 0.0f;
        for (u32 i = 0; i < col; i++) {
            u32 index = col * N + i;
            acc += L[index] * L[index];
        }
        L[col * N + col] = std::sqrt(A[col * N + col] - acc);

        // L[row, col], row>col
        // A[i,j] = L[i,:] * L[j,:]
        // A[col,row] = L[col,:] * L[row,:], L[col,:] ends at col, thus
        // A[col,row] = L[col,:col] * L[row,:col]
        // L[row, col] = (A[col,row] - L[col,:col-1]*L[row,:col-1]) / L[col,col]
        for (u32 row = col + 1; row < N; row++) {
            acc = 0.0f;
            for (u32 i = 0; i < col; i++) {
                acc += L[col * N + i] * L[row * N + i];
            }
            L[row * N + col] = (A[col * N + row] - acc) / L[col * N + col];
        }
    }
}

void cpu_cholesky(const f32 *A, const f32 *y, f32 *x, u32 N) {
    /** solve linear system Ax = y
     *  suppose A is symmatric and positive definite
     *  cholesky decomposes A = L * L^T, where L is lower triangular
     *  Ax = y => LL^Tx = y => Lb = y, L^Tx = b
     *  since L is lower triangular, the solution is obvious
     */

    // decompose A, init L
    std::vector<f32> L = std::vector<f32>(N * N, 0);
    cpu_cholesky_decompose(A, L.data(), N);

    // solve Lb = y, L is lower triangular
    // top down solve b, b0 = y0/L[0,0]
    // y[i] = b[:i] * L[i,:i] =>
    // b[i] = (y[i] - b[:i-1]*L[i,:i-1]) / L[i,i]
    std::vector<f32> b = std::vector<f32>(N, 0);

    for (u32 row = 0; row < N; row++) {
        f32 acc = 0;
        for (u32 i = 0; i < row; i++) {
            acc += b[i] * L[row * N + i];
        }
        b[row] = (y[row] - acc) / L[row * N + row];
    }

    // solve L^T x = b, L^T is upper triangular
    // down up solve, x[N-1] = b[N-1] / Lt[N-1, N-1]
    // b[row] = Lt[row, row:] * x[row:] =>
    // x[row] = (b[row] - Lt[row, row+1:] * x[row+1:]) / Lt[row, row]
    for (u32 row = N; row-- > 0;) {
        // row-- > 0 keeps in u32 bound
        f32 acc = 0;
        for (u32 i = row + 1; i < N; i++) {
            acc += L[i * N + row] * x[i];
        }
        x[row] = (b[row] - acc) / L[row * N + row];
    }
}

void blocked_cholesky_decompose(compute::MetalOpContext &ctx,
                                CholeskyPipelines &pipelines, BufferView A,
                                const u32 N, const u32 Tile) {
    /* compute blocked cholesky decompose in metal
     * A = L L^T, where L is lower triangular
     * suppose caller prepares the necessary pipelines
     */

    // copy A to L
    auto *encoder = ctx.command_buffer()->computeCommandEncoder();

    u32 round = (N + Tile - 1) / Tile;
    for (u32 i = 0; i < round; i++) {
        u32 start = i * Tile;
        // L11
        auto &L11_pipeline = pipelines.l11;
        encoder->setComputePipelineState(&L11_pipeline);
        encoder->setBuffer(A.buffer, A.byte_offset, 0);
        encoder->setBytes(&N, sizeof(u32), 1);
        encoder->setBytes(&start, sizeof(u32), 2);
        encoder->setBytes(&Tile, sizeof(u32), 3);
        encoder->setThreadgroupMemoryLength(Tile * Tile * sizeof(f32), 0);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                      MTL::Size(Tile, Tile, 1));

        // L21
        auto &L21_pipeline = pipelines.l21;
        encoder->setComputePipelineState(&L21_pipeline);
        encoder->setThreadgroupMemoryLength(Tile * Tile * sizeof(f32), 0);
        encoder->setThreadgroupMemoryLength(Tile * Tile * sizeof(f32), 1);
        u32 grid_dim = (N - start - 1) / Tile;
        encoder->dispatchThreadgroups(MTL::Size(1, grid_dim, 1),
                                      MTL::Size(Tile, Tile, 1));

        // update A22
        auto &A22_pipeline = pipelines.update_a22;
        encoder->setComputePipelineState(&A22_pipeline);
        encoder->setThreadgroupMemoryLength(Tile * Tile * sizeof(f32), 0);
        encoder->setThreadgroupMemoryLength(Tile * Tile * sizeof(f32), 1);
        encoder->dispatchThreadgroups(MTL::Size(grid_dim, grid_dim, 1),
                                      MTL::Size(Tile, Tile, 1));
    }
    encoder->endEncoding();
}
void blocked_cholesky(compute::MetalOpContext &ctx,
                      CholeskyPipelines &pipelines, BufferView A, BufferView y,
                      BufferView x, const u32 N, const u32 Tile) {
    // A, y will be used in place
    // caller should be responsible for passing in a copy if necessary
    // suppose Tile size, A valid

    // compute A=LL^T in place
    // // A lower triangle -> L
    blocked_cholesky_decompose(ctx, pipelines, A, N, Tile);
    auto *cmd = ctx.command_buffer();

    // init intermediate x
    MTL::Buffer *intermediate = ctx.device()->newBuffer(
        N * sizeof(f32), MTL::ResourceStorageModeShared);

    {
        // solve Lx = y
        auto *encoder = cmd->computeCommandEncoder();
        u32 round = (N + Tile - 1) / Tile;

        for (u32 i = 0; i < round; i++) {
            u32 start = i * Tile;
            // compute x1
            encoder->setComputePipelineState(&pipelines.forward_x1);
            encoder->setBuffer(A.buffer, A.byte_offset, 0);
            encoder->setBuffer(intermediate, 0, 1);
            encoder->setBuffer(y.buffer, y.byte_offset, 2);
            encoder->setBytes(&N, sizeof(u32), 3);
            encoder->setBytes(&start, sizeof(u32), 4);
            encoder->setBytes(&Tile, sizeof(u32), 5);
            encoder->setThreadgroupMemoryLength(Tile * sizeof(f32), 0);
            encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                          MTL::Size(Tile, 1, 1));

            // update y2
            encoder->setComputePipelineState(&pipelines.forward_update_y2);
            encoder->setThreadgroupMemoryLength(Tile * sizeof(f32), 0);
            u32 grid_dim = (N - start - 1) / Tile;
            encoder->dispatchThreadgroups(MTL::Size(grid_dim, 1, 1),
                                          MTL::Size(Tile, 1, 1));
        }

        // forward solve Lx=y end
        encoder->endEncoding();
    }
    {
        // backward solve L^T x' = x
        auto *encoder = cmd->computeCommandEncoder();
        u32 round = (N + Tile - 1) / Tile;

        for (uint i = 0; i < round; i++) {
            u32 end = N - 1 - i * Tile;

            // compute x2
            encoder->setComputePipelineState(&pipelines.backward_x2);
            encoder->setBuffer(A.buffer, A.byte_offset, 0);
            encoder->setBuffer(x.buffer, x.byte_offset, 1);
            encoder->setBuffer(intermediate, 0, 2);
            encoder->setBytes(&N, sizeof(u32), 3);
            encoder->setBytes(&end, sizeof(u32), 4);
            encoder->setBytes(&Tile, sizeof(u32), 5);
            encoder->setThreadgroupMemoryLength(Tile * sizeof(f32), 0);
            encoder->dispatchThreadgroups(MTL::Size(1, 1, 1),
                                          MTL::Size(Tile, 1, 1));

            // update y1
            encoder->setComputePipelineState(&pipelines.backward_update_y1);
            // end is inclusive, [0, end - tile] has end - tile + 1 elements
            u32 grid_dim = end / Tile;
            encoder->dispatchThreadgroups(MTL::Size(grid_dim, 1, 1),
                                          MTL::Size(Tile, 1, 1));
        }

        // backward solve end
        encoder->endEncoding();
    }

    intermediate->release();
}

} // namespace kernels
