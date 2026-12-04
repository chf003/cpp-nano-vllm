#include <metal_stdlib>
using namespace metal;

// compute rms normalization
// X: [T:D]
// weight: [D]
// epsilon: default 1e-5
// 1 block per row
kernel void rms_norm(device float *X [[buffer(0)]],
                     device const float *weight [[buffer(1)]],
                     constant float &epsilon [[buffer(2)]],
                     constant uint &T [[buffer(3)]],
                     constant uint &D [[buffer(4)]],
                     uint3 threadIdx [[thread_position_in_threadgroup]],
                     uint3 blockIdx [[threadgroup_position_in_grid]],
                     uint3 blockDim [[dispatch_threads_per_threadgroup]],
                     threadgroup float *s [[threadgroup(0)]]) {
    // 1d block per throw
    uint tx = threadIdx.x;
    // suppose [T, 1 , 1] blocks
    uint gy = blockIdx.x;

    if (gy >= T) {
        // return the block
        return;
    }

    float acc = 0.0f;
    for (uint gx = tx; gx < D; gx += blockDim.x) {
        acc += X[ulong(gy) * D + gx] * X[ulong(gy) * D + gx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // suppose s size = blockDim.x
    s[tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // reduce sum
    for (uint active = blockDim.x; active > 1; active = (active + 1) / 2) {
        uint h = (active + 1) / 2;
        if (tx < active && tx + h < active) {
            s[tx] += s[tx + h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float rev_square_sum = rsqrt(s[0] / D + epsilon);

    // compute normalization
    for (uint gx = tx; gx < D; gx += blockDim.x) {
        X[ulong(gy) * D + gx] =
            X[ulong(gy) * D + gx] * rev_square_sum * weight[gx];
    }
}
