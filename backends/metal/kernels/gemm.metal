#include <metal_stdlib>
using namespace metal;

// transpose flag, t = transposed, n = normal
// TODO: use template

// A^T B
// A^T: M * K -> A: K*M
// B: K * N
// Output: M * N
kernel void
mm_tn(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],
      device float *Output [[buffer(2)]], constant uint &M [[buffer(3)]],
      constant uint &K [[buffer(4)]], constant uint &N [[buffer(5)]],
      constant uint &Tile [[buffer(6)]],
      uint3 threadIdx [[thread_position_in_threadgroup]],
      uint3 blockIdx [[threadgroup_position_in_grid]],
      threadgroup float *sA [[threadgroup(0)]],
      threadgroup float *sB [[threadgroup(1)]]) {
    // row, col in output matrix
    // blockDim = (Tile, Tile)
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint row = blockIdx.y * Tile + threadIdx.y;
    uint col = blockIdx.x * Tile + threadIdx.x;

    float acc = 0.0f;
    for (uint base = 0; base < K; base += Tile) {
        uint k = base + threadIdx.y;
        // load sA
        // [row, k] in A^T -> [k, row] in A
        // make sure tx load continuous memory
        uint acol = blockIdx.y * Tile + threadIdx.x;
        sA[ty * Tile + tx] = (k < K && acol < M) ? A[k * M + acol] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load sB
        // [k, col] in B
        // tx is always the col
        uint bcol = blockIdx.x * Tile + threadIdx.x;
        sB[ty * Tile + tx] = (k < K && bcol < N) ? B[k * N + bcol] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // compute tile matrix multiplication
        // add to acc
        for (uint i = 0; i < Tile; i++) {
            // sA [i, row] * sB [i, col]
            acc += sA[i * Tile + ty] * sB[i * Tile + tx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write to Output
    if (row < M && col < N) {
        Output[row * N + col] = acc;
    }
}

// AB^T
// A: M*K
// B: N*K -> B^T: K*N
// Output: M * N
kernel void
mm_nt(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],
      device float *Output [[buffer(2)]], constant uint &M [[buffer(3)]],
      constant uint &K [[buffer(4)]], constant uint &N [[buffer(5)]],
      constant uint &Tile [[buffer(6)]],
      uint3 threadIdx [[thread_position_in_threadgroup]],
      uint3 blockIdx [[threadgroup_position_in_grid]],
      threadgroup float *sA [[threadgroup(0)]],
      threadgroup float *sB [[threadgroup(1)]]) {
    // row, col in output matrix
    // blockDim = (Tile, Tile)
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint row = blockIdx.y * Tile + threadIdx.y;
    uint col = blockIdx.x * Tile + threadIdx.x;

    float acc = 0.0f;
    for (uint base = 0; base < K; base += Tile) {
        uint k = base + threadIdx.x;
        // load sA
        // [row, k] in A
        // make sure tx load continuous memory
        uint arow = blockIdx.y * Tile + threadIdx.y;
        sA[ty * Tile + tx] = (k < K && arow < M) ? A[arow * K + k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load sB
        // [k, col] in B^T -> [col, k] in B
        // tx is always the col
        uint brow = blockIdx.x * Tile + threadIdx.y;
        sB[ty * Tile + tx] = (k < K && brow < N) ? B[brow * K + k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // compute tile matrix multiplication
        // add to acc
        for (uint i = 0; i < Tile; i++) {
            // sA [row, i] * sB [col, i]
            acc += sA[ty * Tile + i] * sB[tx * Tile + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write to Output
    if (row < M && col < N) {
        Output[row * N + col] = acc;
    }
}

// AB
// A: M*K
// B: K*N
// Output: M*N
kernel void
mm_nn(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],
      device float *Output [[buffer(2)]], constant uint &M [[buffer(3)]],
      constant uint &K [[buffer(4)]], constant uint &N [[buffer(5)]],
      constant uint &Tile [[buffer(6)]],
      uint3 threadIdx [[thread_position_in_threadgroup]],
      uint3 blockIdx [[threadgroup_position_in_grid]],
      threadgroup float *sA [[threadgroup(0)]],
      threadgroup float *sB [[threadgroup(1)]]) {
    // row, col in output matrix
    // blockDim = (Tile, Tile)
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint row = blockIdx.y * Tile + threadIdx.y;
    uint col = blockIdx.x * Tile + threadIdx.x;

    float acc = 0.0f;
    for (uint base = 0; base < K; base += Tile) {
        uint k = base + threadIdx.x;
        // load sA
        // [row, k] in A
        // make sure tx load continuous memory
        uint arow = blockIdx.y * Tile + threadIdx.y;
        sA[ty * Tile + tx] = (k < K && arow < M) ? A[arow * K + k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load sB
        // [k, col] in B
        // tx is always the col
        uint bk = base + ty;
        uint bcol = blockIdx.x * Tile + threadIdx.x;
        sB[ty * Tile + tx] = (bk < K && bcol < N) ? B[bk * N + bcol] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // compute tile matrix multiplication
        // add to acc
        for (uint i = 0; i < Tile; i++) {
            // sA [row, i] * sB [i, col]
            acc += sA[ty * Tile + i] * sB[i * Tile + tx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write to Output
    if (row < M && col < N) {
        Output[row * N + col] = acc;
    }
}

// X^T y
// X: K*M, y: K*1
// Output: M*1
kernel void
mm_t1d(device const float *X [[buffer(0)]], device const float *y [[buffer(1)]],
       device float *Output [[buffer(2)]], constant uint &M [[buffer(3)]],
       constant uint &K [[buffer(4)]], constant uint &Tile [[buffer(5)]],
       uint3 threadIdx [[thread_position_in_threadgroup]],
       uint3 blockIdx [[threadgroup_position_in_grid]],
       threadgroup float *s [[threadgroup(0)]]) {
    // suppose 1d block divides y
    // each block compute Output[blockIdx.x*Tile: (blockIdx.x+1)*Tile]
    // using A X^T[blockIdx.x*Tile: (blockIdx.x+1)*Tile, :] * y
    uint ty = threadIdx.x;
    uint gy = blockIdx.x * Tile + ty;

    float acc = 0.0f;
    for (uint base = 0; base < K; base += Tile) {

        // load y Tile to shared memory
        // A Tile only used once per thread, don't need shared memory
        s[ty] = (base + ty < K) ? y[base + ty] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gy < M) {
            for (uint gx = base; gx < min(base + Tile, K); gx++) {
                acc += s[gx - base] * X[gx * M + gy];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write acc to output
    if (gy < M) {
        Output[gy] = acc;
    }
}

// Xy
// X:M*K, y:K*1
// Output:M*1
kernel void
mm_n1d(device const float *X [[buffer(0)]], device const float *y [[buffer(1)]],
       device float *Output [[buffer(2)]], constant uint &M [[buffer(3)]],
       constant uint &K [[buffer(4)]], constant uint &Tile [[buffer(5)]],
       uint3 threadIdx [[thread_position_in_threadgroup]],
       uint3 blockIdx [[threadgroup_position_in_grid]],
       threadgroup float *s [[threadgroup(0)]]) {
    // suppose 1d block divides y
    // each block compute Output[blockIdx.x*Tile: (blockIdx.x+1)*Tile]
    uint ty = threadIdx.x;
    uint gy = blockIdx.x * Tile + ty;

    float acc = 0.0f;
    for (uint base = 0; base < K; base += Tile) {

        // load y Tile to shared memory
        // A Tile only used once per thread, don't need shared memory
        s[ty] = (base + ty < K) ? y[base + ty] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gy < M) {
            for (uint gx = base; gx < min(base + Tile, K); gx++) {
                acc += s[gx - base] * X[gy * K + gx];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write acc to output
    if (gy < M) {
        Output[gy] = acc;
    }
}

// ⍺*Xy+β*b
// X: M*K, y:K*1, b:M*1
// Output:M*1
kernel void
mm_n1d_b(device const float *X [[buffer(0)]],
         device const float *y [[buffer(1)]],
         device const float *b [[buffer(2)]],
         device float *Output [[buffer(3)]], constant uint &M [[buffer(4)]],
         constant uint &K [[buffer(5)]], constant float &alpha [[buffer(6)]],
         constant float &beta [[buffer(7)]], constant uint &Tile [[buffer(8)]],
         uint3 threadIdx [[thread_position_in_threadgroup]],
         uint3 blockIdx [[threadgroup_position_in_grid]],
         threadgroup float *s [[threadgroup(0)]]) {
    // suppose 1d block divides y
    // each block compute Output[blockIdx.x*Tile: (blockIdx.x+1)*Tile]
    // X[blockIdx.x*Tile: (blockIdx.x+1)*Tile, :] * y
    uint ty = threadIdx.x;
    uint gy = blockIdx.x * Tile + ty;

    float acc = 0.0f;
    for (uint base = 0; base < K; base += Tile) {

        // load y Tile to shared memory
        // A Tile only used once per thread, don't need shared memory
        s[ty] = (base + ty < K) ? y[base + ty] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gy < M) {
            for (uint gx = base; gx < min(base + Tile, K); gx++) {
                acc += s[gx - base] * X[gy * K + gx];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write acc to output
    if (gy < M) {
        Output[gy] = alpha * acc + beta * b[gy];
    }
}

// quadratic matrix mul
// y^T Xy -> intermediate ->reduce sum to output: float
// X: M*M, y:M*1
kernel void mm_quadratic(device const float *X [[buffer(0)]],
                         device const float *y [[buffer(1)]],
                         device float *intermediate [[buffer(2)]],
                         constant uint &M [[buffer(3)]],
                         constant uint &Tile [[buffer(4)]],
                         uint3 threadIdx [[thread_position_in_threadgroup]],
                         uint3 blockIdx [[threadgroup_position_in_grid]],
                         threadgroup float *s [[threadgroup(0)]]) {
    uint ty = threadIdx.x;
    uint gy = blockIdx.x * Tile + ty;

    float acc = 0.0f;
    for (uint base = 0; base < M; base += Tile) {

        // load y Tile to shared memory
        // A Tile only used once per thread, don't need shared memory
        s[ty] = (base + ty < M) ? y[base + ty] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gy < M) {
            for (uint gx = base; gx < min(base + Tile, M); gx++) {
                acc += s[gx - base] * X[gy * M + gx];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write to shared memory
    if (gy < M) {
        acc *= y[gy];
    }
    s[ty] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // reduce sum
    for (uint active = Tile; active > 1; active = (active + 1) / 2) {
        uint h = (active + 1) / 2;
        if (ty < active && ty + h < active) {
            s[ty] += s[ty + h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write s[0] to intermediate
    if (ty == 0) {
        intermediate[blockIdx.x] = s[0];
    }
}
