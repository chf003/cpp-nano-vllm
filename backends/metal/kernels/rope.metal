#include <metal_stdlib>
using namespace metal;

// X: [T, H, D], update in place
// w: [D/2], pre-computed positional weight B^(-2i/d)
// positions: [T], token absolute positions in sentence
// rotation theta_i: position * w[i]
// [T,1,1] blocks, [BlockDim, 1, 1] each block
kernel void rope(device float *X [[buffer(0)]],
                 device const float *weight [[buffer(1)]],
                 device const uint *positions [[buffer(2)]],
                 constant uint &H [[buffer(3)]], constant uint &D [[buffer(4)]],
                 uint3 threadIdx [[thread_position_in_threadgroup]],
                 uint3 blockIdx [[threadgroup_position_in_grid]],
                 uint3 blockDim [[dispatch_threads_per_threadgroup]]) {
    // 1 block per token to iterate through [T, H, D/2]
    // X stride [H*D, D, 1]
    ulong stride0 = ulong(H) * D, stride1 = D;
    uint tx = threadIdx.x;
    uint bx = blockIdx.x;
    uint position = positions[bx];

    for (uint col = tx; col < D / 2; col += blockDim.x) {
        // compute cosine, sine
        float theta = position * weight[col];
        float cosine = cos(theta);
        float sine = sin(theta);
        for (uint h = 0; h < H; h++) {
            if (col + D / 2 < D) {
                ulong offset = bx * stride0 + h * stride1 + col;
                // x[i] = x[i]*cosine -x[i+D/2]*sine
                // x[i+D/2] = x[i]*sine + x[i+D/2]*cosine
                float xi = X[offset];
                float xd = X[offset + D / 2];
                X[offset] = xi * cosine - xd * sine;
                X[offset + D / 2] = xi * sine + xd * cosine;
            }
        }
    }
}

// weights: [D/2] compute inplace
// scale = -2.0 * log2(double(B)) / double(D) precomputed in cpu
// 1 block [1, 1, 1] grid, [BlockDim, 1, 1] block
// TODO: 2 step computation introduces rounding error by float
// consider compute weight in cpu with full double precision.
kernel void compute_rope_weights(device float *weights [[buffer(0)]],
                                 constant float &scale [[buffer(1)]],
                                 constant uint &D [[buffer(2)]],
                                 uint3 threadIdx
                                 [[thread_position_in_threadgroup]],
                                 uint3 blockDim
                                 [[dispatch_threads_per_threadgroup]]) {
    uint tx = threadIdx.x;
    for (uint index = tx; index < D / 2; index += blockDim.x) {
        // weights[i] = exp2(float(i) * scale)
        weights[index] = exp2(float(index) * scale);
    }
}
