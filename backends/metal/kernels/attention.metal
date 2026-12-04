#include <metal_stdlib>
using namespace metal;

// paged attention
// Input:
// Q: [T, hq, D]
// layer_cache: [num_blocks, 2, B, hkv, D]
// block_table: [R, max_blocks]
// Positions: [T] token position within sequence
// token_to_request: [T] request id of each token, used to fetch block table
//
// Output:
// Output: [T, hq, D]
//
// 1 block per [T, hq], grid = [T, hq, 1], blockDim = [D, 1, 1]
//   D is small enough even in modern LLM models
// 1. t = blockIdx.x; r = token_to_request[t]; kv_head = blockIdx.y / (hq/hkv);
//    l = positions[t]; j: 0-positions[t]
// 2. block_id = block_table[r*max_blocks+j/B], position_in_block = j%B;
// 3. q = Q[blockIdx.x, blockIdx.y, :]
//    k_j = cache[block_id, 0, position_in_block, kv_head,:];
//    v_j = cache[block_id, 1, position_in_block, kv_head,:];
// 4. qk_j / sqrt(D) -> atten[positions[t], j], atten be shared_memory[Tile]
// 5. softmax, when atten[Tile] is fulfilled, computed Tile max, suppose
// 1<=Tile<=D
//
// 6. atten * V = a0v0+a1v1+...+alvl
kernel void paged_attention(device const float *query [[buffer(0)]],
                            device const float *layer_cache [[buffer(1)]],
                            device const uint *block_table [[buffer(2)]],
                            device const uint *positions [[buffer(3)]],
                            device const uint *token_to_request [[buffer(4)]],
                            device float *output [[buffer(5)]],
                            constant uint &hq [[buffer(6)]],
                            constant uint &hkv [[buffer(7)]],
                            constant uint &D [[buffer(8)]],
                            constant uint &B [[buffer(9)]],
                            constant uint &max_blocks [[buffer(10)]],
                            constant uint &Tile [[buffer(11)]],
                            uint3 threadIdx [[thread_position_in_threadgroup]],
                            uint3 blockIdx [[threadgroup_position_in_grid]],
                            threadgroup float *scores [[threadgroup(0)]],
                            threadgroup float *reduce_buffer [[threadgroup(1)]],
                            threadgroup float *scalars [[threadgroup(2)]]) {

    uint tx = threadIdx.x;
    // t = token index in batch, h = query head index
    uint t = blockIdx.x, h = blockIdx.y;

    uint r = token_to_request[t];
    // [h1, ... h1, h2, ... h2, ..., hkv,... hkv]
    uint kv_head = h / (hq / hkv);
    // context window, 0<=j<=l, attention [l]
    uint l = positions[t];

    // q = [t, h, :]
    ulong query_offset = ulong(t) * hq * D + ulong(h) * D;
    // load query[tx]
    float qi = query[query_offset + tx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // init scalars
    if (tx == 0) {
        scalars[0] = -INFINITY;
        scalars[1] = 0.0f;
    }
    // stores final output[tx]
    float acc = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // stride in layer_cache
    ulong cache_stride2 = hkv * D;
    ulong cache_stride1 = B * cache_stride2;
    ulong cache_stride0 = 2 * cache_stride1;
    for (uint j = 0; j <= l; j++) {
        // compute q*k_j
        // block_id = block_table[r*max_blocks+ j/B]
        // k = [block_id, 0, j%B, kv_head, :]
        // v = [block_id, 1, j%B, kv_head, :]
        // stride = [2*B*hkv*D, B*hkv*D, hkv*D, D, 1]
        ulong block_table_offset = ulong(r) * max_blocks + j / B;
        ulong k_offset = block_table[block_table_offset] * cache_stride0 +
                         j % B * cache_stride2 + kv_head * D + tx;
        // qi*ki
        // reduce_buffer: [D]
        reduce_buffer[tx] = layer_cache[k_offset] * qi;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // reduce sum
        for (uint active = D; active > 1; active = (active + 1) / 2) {
            uint h_active = (active + 1) / 2;
            if (tx < active && tx + h_active < active) {
                reduce_buffer[tx] += reduce_buffer[tx + h_active];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // divide by sqrt(D)
        if (tx == 0) {
            // write to scores: [Tile]
            scores[j % Tile] = reduce_buffer[tx] * rsqrt(float(D));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // if Tile filled, do online softmax
        // scalars: [2], out: [D]
        //
        // scalars[0] = max(block scores), keeps block max
        // scalars[1] = sum(e^(score-scalars[0]))
        // out = sum(e^(score_j-scalars[0])*v_j) / scalars[1]
        // if current block max > existing block max,
        // new_max = max(old_max, new_max)
        // scalars[1] = scalars[1] * e^(old_max - new_max)
        // out = out*e^(old_max-new_max)
        // scalars[0] = new_max
        if (j % Tile == Tile - 1 || j == l) {

            uint valid_count = j % Tile + 1;
            uint tile_base = j - j % Tile;

            // reuse reduce buffer for max reduce
            if (tx < valid_count) {
                reduce_buffer[tx] = scores[tx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint active = valid_count; active > 1;
                 active = (active + 1) / 2) {
                uint half_active = (active + 1) / 2;
                if (tx < active && tx + half_active < active) {
                    reduce_buffer[tx] =
                        max(reduce_buffer[tx], reduce_buffer[tx + half_active]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // online softmax
            float tile_max = reduce_buffer[0];
            float old_max = scalars[0];
            float new_max = max(old_max, tile_max);
            float scale = exp(old_max - new_max);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // reduce sum
            if (tx < valid_count) {
                float p = exp(scores[tx] - new_max);
                reduce_buffer[tx] = p;
                scores[tx] = p;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint active = valid_count; active > 1;
                 active = (active + 1) / 2) {
                uint half_active = (active + 1) / 2;
                if (tx < active && tx + half_active < active) {
                    reduce_buffer[tx] += reduce_buffer[tx + half_active];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tx == 0) {
                scalars[0] = new_max;
                scalars[1] = scalars[1] * scale + reduce_buffer[0];
            }
            acc *= scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // out+=scores[j]*vj
            for (uint i = 0; i < valid_count; i++) {
                uint pos = tile_base + i;
                ulong block_table_offset = ulong(r) * max_blocks + pos / B;
                ulong v_offset =
                    block_table[block_table_offset] * cache_stride0 +
                    cache_stride1 + pos % B * cache_stride2 + kv_head * D + tx;
                acc += scores[i] * layer_cache[v_offset];
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // softmax normalization
    // output: [T, hq, D] same to query
    output[query_offset + tx] = acc / scalars[1];
}

// TODO: use SIMD-group/warp
