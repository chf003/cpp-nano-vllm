#include "cholesky.hpp"
#include <cmath>
#include <mach/mach_types.h>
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

} // namespace kernels
