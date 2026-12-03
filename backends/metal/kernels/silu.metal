#include <metal_stdlib>
using namespace metal;

inline float silu(float x) { return fast::divide(x, 1.0f + fast::exp(-x)); }

// input Z: [T, 2*I], gated and up projected intermediate result
// output X: [T, I]
// (y, x) in range [T, I], g=Z[y,x], u=Z[y, x+I]
// X[y, x] = g/(1+e^-g) * u
kernel void silu_mul(device const float *Z [[buffer(0)]],
                     device float *X [[buffer(1)]],
                     constant uint &T [[buffer(2)]],
                     constant uint &I [[buffer(3)]],
                     uint3 threadIdx [[thread_position_in_threadgroup]],
                     uint3 blockIdx [[threadgroup_position_in_grid]],
                     uint3 blockDim [[dispatch_threads_per_threadgroup]]) {
    // suppose 2d blocks divides [T, I]
    // set dim.y = T when T is small
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = blockDim.x * blockIdx.x + tx, gy = blockDim.y * blockIdx.y + ty;

    if (gx < I && gy < T) {
        ulong global_index = ulong(gy) * 2 * I + gx;
        ulong target_index = ulong(gy) * I + gx;
        X[target_index] = silu(Z[global_index]) * Z[global_index + I];
    }
}
