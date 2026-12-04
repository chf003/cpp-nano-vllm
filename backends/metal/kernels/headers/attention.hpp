#pragma once
#include "compute/dtype.hpp"
#include "gemm.hpp"
#include "norm.hpp"
#include "rope.hpp"
#include "scatter.hpp"
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>

namespace kernels {

struct AttentionPipelines {
    MTL::ComputePipelineState &attention;
};

struct AttentionLayerPipelines {
    GemmNTPipelines &mm_nt;
    WriteKVCachePipelines &write_kv_cache;
    RMSNormPipelines &rms_norm;
    RoPEPipelines &rope;
    AttentionPipelines &attention;
};

struct AttentionMetaData {
    // q, k, v heads
    u32 hq;
    u32 hkv;

    // shapes
    u32 T;
    u32 D; // hidden dimension
    u32 H; // input dimension
    u32 B; // tokens per block
    u32 max_blocks;
    u32 attention_Tile = 32;
};

void attention(compute::MetalOpContext &ctx, AttentionPipelines &pipelines,
               BufferView query, BufferView layer_cache, BufferView block_table,
               BufferView positions, BufferView token_to_request,
               BufferView output, AttentionMetaData &meta);

// launch the whole attention workflow
// 1. input tokens after embedding layer X: [T, H]
// 2. QKV projections: XW^T
// Q weights: [W_h1, W_h2, ...W_hq] = [hq*D, H]
// KV weights: [2, hkv*D, H] = [[W_k_h1, ...W_k_hkv], [W_v_h1, ..., W_v_hkv]]
// Q [T, hq, D], K/V [T, hkv, D]
// 3. Rope on Q, K, needs precomputed rope_weight
// 4. write k,v to cache, needs slot mapping
// [T, hkv, D] writes to [num_blocks, 2, B, hkv, D]
// 5. paged_attention(Q, cache, block_table_2d, query_start_loc, positions,)
// -> [T, hq, D]
// 6.Out proj -> [T, D]
void attention_layer(compute::MetalOpContext &ctx,
                     AttentionLayerPipelines &pipelines,
                     AttentionMetaData &meta, BufferView X, BufferView Wqkv,
                     BufferView layer_cache, BufferView slot_mapping,
                     BufferView rope_weight, BufferView positions,
                     BufferView rms_norm_weight, float rms_epsilon,
                     BufferView block_table, BufferView token_to_request,
                     BufferView W_out, BufferView output);

} // namespace kernels
