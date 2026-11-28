#include <metal_stdlib>
using namespace metal;

kernel void blocked_cholesky_decompose_solve_L11(
    device float *A [[buffer(0)]], constant uint &N [[buffer(1)]],
    constant uint &start [[buffer(2)]], constant uint &Tile [[buffer(3)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    threadgroup float *s [[threadgroup(0)]]) {
    /* decompose the upper left block matrix
     * suppose only 1 block
     */

    // matrix block A[start:start+dim, start:start+dim]
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = start + tx, gy = start + ty;

    // active block
    const uint dim = min(Tile, N - start);

    // load shared memory
    s[ty * Tile + tx] = (gx < N && gy < N) ? A[gy * N + gx] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // decompose matrix block
    // top down, L00 -> Li0 = Ai0/L00
    // update A[1:, 1:] = B + L[1:]^T L[1:] =>
    // update only the lower triangle
    // A[i,j] -= L[i]L[j], i, j>1 and i>j
    for (uint i = 0; i < dim; i++) {
        // compute L[i,i]
        if (tx == i && ty == i) {
            s[ty * Tile + tx] = sqrt(s[ty * Tile + tx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // compute L[j,i] j>i
        if (ty > i && tx == i) {
            s[ty * Tile + tx] /= s[i * Tile + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // update remaining
        if (ty > i && tx > i && ty >= tx && ty < dim && tx < dim) {
            s[ty * Tile + tx] -= (s[ty * Tile + i] * s[tx * Tile + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // lower triangle of s is the L write back to A
    if (gx < N && gy < N) {
        A[gy * N + gx] = ty >= tx ? s[ty * Tile + tx] : 0;
    }
}

kernel void blocked_cholesky_decompose_solve_L21(
    device float *A [[buffer(0)]], constant uint &N [[buffer(1)]],
    constant uint &start [[buffer(2)]], constant uint &Tile [[buffer(3)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    threadgroup float *sA [[threadgroup(0)]],
    threadgroup float *sL [[threadgroup(1)]]) {
    // A[start+N:, start:start+N] = L21 L11^T
    // each row can be computed independently
    // L21[i,:] L11^T = A[start+N+i, :start+N]

    if (start + Tile >= N) {
        return;
    }

    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = start + tx, gy = start + Tile + blockIdx.y * Tile + ty;

    // load L11
    sL[ty * Tile + tx] = A[(start + ty) * N + start + tx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // load A21
    sA[ty * Tile + tx] = (gy < N && gx < N) ? A[gy * N + gx] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // column by column
    for (uint col = 0; col < Tile; col++) {
        if (tx == col) {
            float acc = 0;
            for (uint j = 0; j < col; j++) {
                // sum L21[ty,j] * L11^T[j, col]
                acc += sA[ty * Tile + j] * sL[col * Tile + j];
            }

            sA[ty * Tile + tx] =
                (sA[ty * Tile + tx] - acc) / sL[col * Tile + col];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write back to A
    if (gy < N && gx < N) {
        A[gy * N + gx] = sA[ty * Tile + tx];
    }
}

kernel void blocked_cholesky_decompose_update_A22(
    device float *A [[buffer(0)]], constant uint &N [[buffer(1)]],
    constant uint &start [[buffer(2)]], constant uint &Tile [[buffer(3)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    threadgroup float *s1 [[threadgroup(0)]],
    threadgroup float *s2 [[threadgroup(1)]]) {
    // A' = A - L21 L21^T
    // Aij tile - L21 i tile L21 j tile
    if (start + Tile >= N) {
        // computation completed, no need to update
        // make sure L11 lower triangle element always positive
        return;
    }
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = start + Tile + blockIdx.x * Tile + tx,
         gy = start + Tile + blockIdx.y * Tile + ty;
    // Load L21's row tile
    s1[ty * Tile + tx] =
        (gy < N && (start + tx) < N) ? A[gy * N + start + tx] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load L21's col tile
    s2[ty * Tile + tx] =
        ((start + Tile + blockIdx.x * Tile + ty) < N && (start + tx) < N)
            ? A[(start + Tile + blockIdx.x * Tile + ty) * N + start + tx]
            : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // mat mul
    float acc = 0;
    for (uint i = 0; i < Tile; i++) {
        // s1[ty,:] * s2[tx,:]
        acc += s1[ty * Tile + i] * s2[tx * Tile + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // update A block
    if (gy < N && gx < N) {
        A[gy * N + gx] -= acc;
    }
}
