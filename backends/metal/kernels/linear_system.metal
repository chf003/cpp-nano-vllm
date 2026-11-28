#include <metal_stdlib>
using namespace metal;

kernel void solve_lower_triangular_linear_system_x1(
    device const float *L [[buffer(0)]], device float *x [[buffer(1)]],
    device const float *y [[buffer(2)]], constant uint &N [[buffer(3)]],
    constant uint &start [[buffer(4)]], constant uint &Tile [[buffer(5)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    threadgroup float *s [[threadgroup(0)]]) {
    // solve L[start:start+Tile, start:start+Tile] x[start:start+Tile] =
    // y[start:start+Tile]

    // must be computed sequentially
    // x0 -> x1 -> x2 -> ...
    uint tx = threadIdx.x;
    uint gx = start + tx;

    // init shared memory
    s[tx] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint col = 0; col < Tile; col++) {
        if (start + col >= N) {
            break;
        }

        // compute x[start+col]
        if (tx == col) {
            s[tx] = (y[gx] - s[tx]) / L[gx * N + gx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // update remaining s[tx]
        if (tx > col && gx < N) {
            s[tx] += s[col] * L[gx * N + start + col];
        }
    }

    // write s to x
    if (gx < N) {
        x[gx] = s[tx];
    }
}

kernel void solve_lower_triangular_linear_system_update_y2(
    device const float *L [[buffer(0)]], device float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant uint &N [[buffer(3)]],
    constant uint &start [[buffer(4)]], constant uint &Tile [[buffer(5)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    threadgroup float *s [[threadgroup(0)]]) {
    // y -= L21 * x[start: staret+Tile]
    // one row per thread

    if (start + Tile >= N) {
        return;
    }

    uint ty = threadIdx.x;
    uint gy = start + Tile + blockIdx.x * Tile + ty;

    // load x
    s[ty] = x[start + ty];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gy < N) {
        float acc = 0;
        for (uint col = 0; col < Tile; col++) {
            // L[gy, start + col] * s[col]
            acc += L[gy * N + start + col] * s[col];
        }
        y[gy] -= acc;
    }
}

kernel void solve_upper_triangular_linear_system_x2(
    device const float *L [[buffer(0)]], device float *x [[buffer(1)]],
    device const float *y [[buffer(2)]], constant uint &N [[buffer(3)]],
    constant uint &end [[buffer(4)]], constant uint &Tile [[buffer(5)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    threadgroup float *s [[threadgroup(0)]]) {
    // L passed in as lower trinagular
    // solve L^T x = y
    // solve down to up
    uint tx = threadIdx.x;
    uint gx = end - tx;

    s[tx] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint col = 0; col < Tile; col++) {
        if (end < col) {
            break;
        }

        if (tx == col) {
            s[tx] = (y[gx] - s[tx]) / L[gx * N + gx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // update s
        if (tx > col && end >= tx) {
            s[tx] += s[col] * L[(end - col) * N + gx];
        }
    }
    // write s to x
    if (gx < N) {
        x[gx] = s[tx];
    }
}

kernel void solve_upper_triangular_linear_update_y1(
    device const float *L [[buffer(0)]], device float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant uint &N [[buffer(3)]],
    constant uint &end [[buffer(4)]], constant uint &Tile [[buffer(5)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    threadgroup float *s [[threadgroup(0)]]) {
    // one row per thread
    if (end < Tile) {
        return;
    }

    uint ty = threadIdx.x;
    uint gy = end - Tile - (blockIdx.x * Tile + ty);

    // load x
    s[ty] = x[end - ty];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (blockIdx.x * Tile + ty <= end - Tile) {
        float acc = 0;
        for (uint col = 0; col < Tile; col++) {
            // L[gy, start + col] * s[col]
            acc += L[(end - col) * N + gy] * s[col];
        }
        y[gy] -= acc;
    }
}
