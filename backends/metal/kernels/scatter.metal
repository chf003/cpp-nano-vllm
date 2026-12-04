#include <metal_stdlib>
using namespace metal;

// usage of uint, ulong
// uint: input dimensions, thread coordinates, token_ids
// ulong: physical slots, block ids, stride, flattened offsets, element count

// kernel to write kv cache
// keys: [T, H, D]
// values: [T, H, D]
// slot_mapping: [T]
// layer_cache: [num_blocks, 2, B, H, D]
// T: batch size, token ids
// H: num_heads, D: head dimension
// B: tokens per block
kernel void
write_kv_cache(device const float *keys [[buffer(0)]],
               device const float *values [[buffer(1)]],
               device const ulong *slot_mapping [[buffer(2)]],
               device float *layer_cache [[buffer(3)]],
               constant uint &T [[buffer(4)]], constant uint &H [[buffer(5)]],
               constant uint &D [[buffer(6)]], constant uint &B [[buffer(7)]],
               uint3 threadIdx [[thread_position_in_threadgroup]],
               uint3 blockIdx [[threadgroup_position_in_grid]],
               uint3 blockDim [[dispatch_threads_per_threadgroup]]) {
    // interpret k, v as [T, H*D]
    // use 2d grid, y-> T, x-> H*D
    // suppose H*D within u32 limit
    uint tx = threadIdx.x, ty = threadIdx.y;
    uint gx = blockIdx.x * blockDim.x + tx, gy = blockIdx.y * blockDim.y + ty;
    ulong stride = ulong(H) * D;

    if (gy < T && gx < stride) {
        // slot_mapping -> block id, position in block
        ulong slot_id = slot_mapping[gy];
        ulong block_id = slot_id / B;
        uint pos = slot_id % B;

        // write keys[gy, gx] to cache[block_id, 0, pos, gx]
        // stride [2*B*H*D,B*H*D, D*H, 1]
        // write values[gy, gx] to cache[block_id, 1, pos, gx]

        ulong stride1 = B * stride;
        layer_cache[block_id * 2 * stride1 + pos * stride + gx] =
            keys[gy * stride + gx];
        layer_cache[block_id * 2 * stride1 + stride1 + pos * stride + gx] =
            values[gy * stride + gx];
    }
}
