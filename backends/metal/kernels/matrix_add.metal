#include <metal_stdlib>
using namespace metal;

// A: M, N; B:M,N; Output: M,N
// 1d case pass in N=1
kernel void matrix_add(device const float *A [[buffer(0)]],
                       device const float *B [[buffer(1)]],
                       device float *Output [[buffer(2)]], constant uint &M,
                       constant uint &N,
                       uint3 threadIdx [[thread_position_in_threadgroup]],
                       uint3 blockIdx [[threadgroup_position_in_grid]],
                       uint3 blockDim [[dispatch_threads_per_threadgroup]]) {
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = blockIdx.x * blockDim.x + tx, gy = blockIdx.y * blockDim.y + ty;
    uint index = gy * N + gx;

    if (gx < N && gy < M) {
        Output[index] = A[index] + B[index];
    }
}
