#include <metal_stdlib>
using namespace metal;

template <typename T>
kernel void
add_vec(device const T *a [[buffer(0)]], device const T *b [[buffer(1)]],
        device T *output [[buffer(2)]], constant ulong &N [[buffer(3)]],
        uint tid [[thread_position_in_threadgroup]],
        uint blockDim [[threads_per_threadgroup]],
        uint bid [[threadgroup_position_in_grid]]) {
    ulong gid = ulong(blockDim) * bid + tid;
    if (gid < N) {
        output[gid] = a[gid] + b[gid];
    }
}

// Generate typed entry points from the shared implementation.
template [[host_name("add_vec_f32")]]
kernel void add_vec(device const float *, device const float *, device float *,
                    constant ulong &, uint, uint, uint);

template [[host_name("add_vec_u8")]]
kernel void add_vec(device const uchar *, device const uchar *, device uchar *,
                    constant ulong &, uint, uint, uint);

template [[host_name("add_vec_i32")]]
kernel void add_vec(device const int *, device const int *, device int *,
                    constant ulong &, uint, uint, uint);
