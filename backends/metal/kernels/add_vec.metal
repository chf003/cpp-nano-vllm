#include <metal_stdlib>
using namespace metal;

kernel void add_vec_kernel(device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]]){
        uint gid = bdim * bid + tid;
        output[gid] = a[gid] + b[gid];
    }
