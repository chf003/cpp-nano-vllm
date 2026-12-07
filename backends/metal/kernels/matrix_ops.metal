#include <metal_stdlib>
using namespace metal;

// A: M, N; B:M,N; Output: M,N
// 1d case pass in N=1
kernel void matrix_add(device const float *A [[buffer(0)]],
                       device const float *B [[buffer(1)]],
                       device float *Output [[buffer(2)]],
                       constant float &alpha [[buffer(3)]],
                       constant float &beta [[buffer(4)]],
                       constant uint &M [[buffer(5)]],
                       constant uint &N [[buffer(6)]],
                       uint3 threadIdx [[thread_position_in_threadgroup]],
                       uint3 blockIdx [[threadgroup_position_in_grid]],
                       uint3 blockDim [[dispatch_threads_per_threadgroup]]) {
    // Output = alpha*A + beta*B
    // beta= -1 when subtraction is required.

    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = blockIdx.x * blockDim.x + tx, gy = blockIdx.y * blockDim.y + ty;
    uint index = gy * N + gx;

    if (gx < N && gy < M) {
        Output[index] = alpha * A[index] + beta * B[index];
    }
}

// update in place
// A = alpha*A + beta*B
kernel void matrix_update(device float *A [[buffer(0)]],
                          device const float *B [[buffer(1)]],
                          constant float &alpha [[buffer(2)]],
                          constant float &beta [[buffer(3)]],
                          constant uint &M [[buffer(4)]],
                          constant uint &N [[buffer(5)]],
                          uint3 threadIdx [[thread_position_in_threadgroup]],
                          uint3 blockIdx [[threadgroup_position_in_grid]],
                          uint3 blockDim [[dispatch_threads_per_threadgroup]]) {
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = blockIdx.x * blockDim.x + tx, gy = blockIdx.y * blockDim.y + ty;
    uint index = gy * N + gx;

    if (gx < N && gy < M) {
        A[index] = alpha * A[index] + beta * B[index];
    }
}

// dot product
// a[block]^T * b[block] -> intermediate[blockidx]
// intermediate should have size blockDim
kernel void blocked_dot_prod(device const float *a [[buffer(0)]],
                             device const float *b [[buffer(1)]],
                             device float *intermediate [[buffer(2)]],
                             constant uint &M [[buffer(3)]],
                             uint3 threadIdx [[thread_position_in_threadgroup]],
                             uint3 blockIdx [[threadgroup_position_in_grid]],
                             uint3 blockDim
                             [[dispatch_threads_per_threadgroup]],
                             threadgroup float *s [[threadgroup(0)]]) {
    // suppose shared memory size = block_dim
    uint tx = threadIdx.x;
    uint gx = blockIdx.x * blockDim.x + tx;

    // load to shared memory
    s[tx] = (gx < M) ? a[gx] * b[gx] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // reduce sum
    for (uint active = blockDim.x; active > 1; active = (active + 1) / 2) {
        uint h = (active + 1) / 2;
        if (tx < h) {
            s[tx] += (tx + h < active) ? s[tx + h] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write to output
    if (tx == 0) {
        intermediate[blockIdx.x] = s[0];
    }
}

// self dot product
// a[block]^T * a[block] -> intermediate[blockidx]
kernel void
blocked_self_dot_prod(device const float *a [[buffer(0)]],
                      device float *intermediate [[buffer(1)]],
                      constant uint &M [[buffer(2)]],
                      uint3 threadIdx [[thread_position_in_threadgroup]],
                      uint3 blockIdx [[threadgroup_position_in_grid]],
                      uint3 blockDim [[dispatch_threads_per_threadgroup]],
                      threadgroup float *s [[threadgroup(0)]]) {
    // suppose shared memory size = block_dim
    uint tx = threadIdx.x;
    uint gx = blockIdx.x * blockDim.x + tx;

    // load to shared memory
    s[tx] = (gx < M) ? a[gx] * a[gx] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // reduce sum
    for (uint active = blockDim.x; active > 1; active = (active + 1) / 2) {
        uint h = (active + 1) / 2;
        if (tx < h) {
            s[tx] += (tx + h < active) ? s[tx + h] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // write to output
    if (tx == 0) {
        intermediate[blockIdx.x] = s[0];
    }
}

// vector sum
// single block
kernel void vec_reduce_sum(device const float *a [[buffer(0)]],
                           device float *output [[buffer(1)]],
                           constant uint &M [[buffer(2)]],
                           uint3 threadIdx [[thread_position_in_threadgroup]],
                           uint3 blockDim [[dispatch_threads_per_threadgroup]],
                           threadgroup float *s [[threadgroup(0)]]) {
    uint tx = threadIdx.x;

    // suppose not overflow
    float acc = 0.0f;
    for (uint base = 0; base < M; base += blockDim.x) {
        uint gx = base + tx;
        // load to shared memory
        s[tx] = (gx < M) ? a[gx] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // reduce sum
        for (uint active = blockDim.x; active > 1; active = (active + 1) / 2) {
            uint h = (active + 1) / 2;
            if (tx < h) {
                s[tx] += (tx + h < active) ? s[tx + h] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // write to acc
        if (tx == 0) {
            acc += s[0];
        }
    }

    if (tx == 0) {
        // suppose output is (1) buffer
        output[0] = acc;
    }
}

// vector arg max
// row length = num_total_token_ids > 50k
kernel void vec_blocked_argmax(device const float *a [[buffer(0)]],
                               device uint *intermediate [[buffer(1)]],
                               constant uint &M [[buffer(2)]],
                               uint3 threadIdx
                               [[thread_position_in_threadgroup]],
                               uint3 blockIdx [[threadgroup_position_in_grid]],
                               uint3 blockDim
                               [[dispatch_threads_per_threadgroup]],
                               threadgroup float *sval [[threadgroup(0)]],
                               threadgroup uint *sidx [[threadgroup(1)]]) {
    uint tx = threadIdx.x;
    uint gx = blockIdx.x * blockDim.x + tx;
    // load block to shared memory
    sval[tx] = (gx < M) ? a[gx] : -INFINITY;
    sidx[tx] = gx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // reduce argmax
    for (uint active = blockDim.x; active > 1; active = (active + 1) / 2) {
        uint h = (active + 1) / 2;
        if (tx < active && tx + h < active) {
            if (sval[tx] < sval[tx + h] ||
                (sval[tx] == sval[tx + h] && sidx[tx + h] < sidx[tx])) {
                sval[tx] = sval[tx + h];
                sidx[tx] = sidx[tx + h];
            }
            // else continue
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tx == 0) {
        intermediate[blockIdx.x] = sidx[0];
    }
}

// arg max reduce
kernel void
vec_reduce_blocked_arg_max(device const float *a [[buffer(0)]],
                           device const uint *intermediate [[buffer(1)]],
                           device uint *output [[buffer(2)]],
                           constant uint &M [[buffer(3)]],
                           uint3 threadIdx [[thread_position_in_threadgroup]],
                           uint3 blockDim [[dispatch_threads_per_threadgroup]],
                           threadgroup float *sval [[threadgroup(0)]],
                           threadgroup uint *sidx [[threadgroup(1)]]) {
    // suppose 1 block
    uint tx = threadIdx.x;
    sval[tx] = -INFINITY;
    sidx[tx] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint gx = tx; gx < M; gx += blockDim.x) {
        uint index = intermediate[gx];
        float target = a[index];
        if (sval[tx] < target) {
            sval[tx] = target;
            sidx[tx] = index;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // reduce argmax
    for (uint active = blockDim.x; active > 1; active = (active + 1) / 2) {
        uint h = (active + 1) / 2;
        if (tx < active && tx + h < active) {
            if (sval[tx] < sval[tx + h] ||
                (sval[tx] == sval[tx + h] && sidx[tx + h] < sidx[tx])) {
                sval[tx] = sval[tx + h];
                sidx[tx] = sidx[tx + h];
            }
            // else continue
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tx == 0) {
        output[0] = sidx[0];
    }
}

// TODO:
//  matrix arg max by row
//  input A: [T: vocab_size] -> intermediate: [T: grid_dim_x]
//  intermediate -> output token_ids: [T]
kernel void
matrix_blocked_argmax(device const float *A [[buffer(0)]],
                      device uint *intermediate [[buffer(1)]],
                      constant uint &T [[buffer(2)]],
                      constant uint &M [[buffer(3)]],
                      uint3 threadIdx [[thread_position_in_threadgroup]],
                      uint3 blockIdx [[threadgroup_position_in_grid]],
                      uint3 blockDim [[dispatch_threads_per_threadgroup]],
                      threadgroup float *sval [[threadgroup(0)]],
                      threadgroup uint *sidx [[threadgroup(1)]]) {}
