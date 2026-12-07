#include <metal_stdlib>
using namespace metal;

// TODO:rename to gather
// weights: N*D
// token_ids: 1*n TokenID
// Output: n*D
kernel void embed(device const uint *token_ids [[buffer(0)]],
                  device const float *weights [[buffer(1)]],
                  device float *output [[buffer(2)]],
                  constant uint &N [[buffer(3)]],
                  constant uint &D [[buffer(4)]],
                  constant uint &n [[buffer(5)]],
                  uint3 threadIdx [[thread_position_in_threadgroup]],
                  uint3 blockIdx [[threadgroup_position_in_grid]],
                  uint3 blockDim [[dispatch_threads_per_threadgroup]]) {
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = blockIdx.x * blockDim.x + tx, gy = blockIdx.y * blockDim.y + ty;

    // write weights[token_ids[gy], gx] -> output[gy, gx]
    if (gy < n && gx < D) {
        uint token_id = token_ids[gy];
        // gy*D can overflow
        output[ulong(gy) * D + gx] = weights[ulong(token_id) * D + gx];
    }
}
