#include "attention.hpp"
#include "common.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "gemm.hpp"
#include "norm.hpp"
#include "rope.hpp"
#include "scatter.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLResource.hpp>
#include <Metal/MTLTypes.hpp>
#include <vector>

namespace kernels {

void attention(compute::MetalOpContext &ctx, AttentionPipelines &pipelines,
               BufferView query, BufferView layer_cache, BufferView block_table,
               BufferView positions, BufferView token_to_request,
               BufferView output, AttentionMetaData &meta) {
    MTL::CommandBuffer *cmd = ctx.command_buffer();
    auto encoder = cmd->computeCommandEncoder();

    encoder->setComputePipelineState(&pipelines.attention);
    encoder->setBuffer(query.buffer, query.byte_offset, 0);
    encoder->setBuffer(layer_cache.buffer, layer_cache.byte_offset, 1);
    encoder->setBuffer(block_table.buffer, block_table.byte_offset, 2);
    encoder->setBuffer(positions.buffer, positions.byte_offset, 3);
    encoder->setBuffer(token_to_request.buffer, token_to_request.byte_offset,
                       4);
    encoder->setBuffer(output.buffer, output.byte_offset, 5);
    encoder->setBytes(&meta.hq, sizeof(u32), 6);
    encoder->setBytes(&meta.hkv, sizeof(u32), 7);
    encoder->setBytes(&meta.D, sizeof(u32), 8);
    encoder->setBytes(&meta.B, sizeof(u32), 9);
    encoder->setBytes(&meta.max_blocks, sizeof(u32), 10);
    encoder->setBytes(&meta.attention_Tile, sizeof(u32), 11);

    const auto scores_bytes =
        ((meta.attention_Tile * sizeof(f32) + 15) / 16) * 16;
    const auto reduce_buffer_bytes = ((meta.D * sizeof(f32) + 15) / 16) * 16;

    encoder->setThreadgroupMemoryLength(scores_bytes, 0);
    encoder->setThreadgroupMemoryLength(reduce_buffer_bytes, 1);
    encoder->setThreadgroupMemoryLength(4 * sizeof(f32),
                                        2); // metal requires 16*k bytes
    encoder->dispatchThreadgroups(MTL::Size(meta.T, meta.hq, 1),
                                  MTL::Size(meta.D, 1, 1));
    encoder->endEncoding();
}

void attention_layer(compute::MetalOpContext &ctx,
                     AttentionLayerPipelines &pipelines,
                     AttentionMetaData &meta, BufferView X, BufferView Wqkv,
                     BufferView layer_cache, BufferView slot_mapping,
                     BufferView rope_weight, BufferView positions,
                     BufferView rms_norm_weight, float rms_epsilon,
                     BufferView block_table, BufferView token_to_request,
                     BufferView W_out, BufferView output) {
    // QKV projections: XW^T
    // X: [T, H]
    // Wq: [hq*D, H]
    // Wkv: [2, hkv*D, H] -> [2*hkv*D, H]
    // X^Wq -> [T, hq*D]
    // X^Wkv -> [T, 2*hkv*D] = [T, 2, hkv, D]
    // Suppose Wq,Wkv is packed into Wqkv = [hq*D+2*hkv*D, H]
    // -> Output: [T, hq*D+2*hkv*D]

    // TODO: tensor side should support packing tensor, copying
    //      incontinuous memory, saved weight->packed continuous memory

    // u32 qkv_dim =
    //     (u64(meta.hq) + meta.hkv * 2) * meta.D; // u32 is safe for most
    //     models
    // NS::SharedPtr<MTL::Buffer> qkv = NS::TransferPtr(ctx.device()->newBuffer(
    //     qkv_dim * meta.T * sizeof(f32), MTL::StorageModeShared));

    NS::SharedPtr<MTL::Buffer> query = NS::TransferPtr(ctx.device()->newBuffer(
        u64(meta.hq) * meta.D * meta.T * sizeof(f32), MTL::StorageModeShared));
    NS::SharedPtr<MTL::Buffer> key = NS::TransferPtr(ctx.device()->newBuffer(
        u64(meta.hkv) * meta.D * meta.T * sizeof(f32), MTL::StorageModeShared));
    NS::SharedPtr<MTL::Buffer> value = NS::TransferPtr(ctx.device()->newBuffer(
        u64(meta.hkv) * meta.D * meta.T * sizeof(f32), MTL::StorageModeShared));

    u64 wk_byte_offset =
        Wqkv.byte_offset + u64{meta.hq} * meta.D * meta.H * sizeof(f32);
    u64 wv_byte_offset =
        wk_byte_offset + u64(meta.hkv) * meta.D * meta.H * sizeof(f32);
    mm_nt(ctx, pipelines.mm_nt, X, Wqkv, query.get(), meta.T, meta.H,
          meta.hq * meta.D);
    mm_nt(ctx, pipelines.mm_nt, X, BufferView{Wqkv.buffer, wk_byte_offset},
          key.get(), meta.T, meta.H, meta.hkv * meta.D);
    mm_nt(ctx, pipelines.mm_nt, X, BufferView{Wqkv.buffer, wv_byte_offset},
          value.get(), meta.T, meta.H, meta.hkv * meta.D);
    ctx.submit("qkv projection");

    // rms norm
    // suppose rms_norm_weight is packed [2, D] q_weight, k_weight
    rms_norm(ctx, pipelines.rms_norm, query.get(), rms_norm_weight, rms_epsilon,
             meta.T * meta.hq, meta.D);
    rms_norm(ctx, pipelines.rms_norm, key.get(),
             {rms_norm_weight.buffer,
              rms_norm_weight.byte_offset + meta.D * sizeof(f32)},
             rms_epsilon, meta.T * meta.hkv, meta.D);
    ctx.submit("rms norm");

    // rope q, k
    // positions are uint in kernel side
    // TODO: use ulong or pass in u32 positions
    rope(ctx, pipelines.rope, query.get(), rope_weight, positions, meta.T,
         meta.hq, meta.D);
    rope(ctx, pipelines.rope, key.get(), rope_weight, positions, meta.T,
         meta.hkv, meta.D);
    ctx.submit("rope");

    // write kv to cache
    write_kv_cache(ctx, pipelines.write_kv_cache, key.get(), value.get(),
                   slot_mapping, layer_cache, meta.T, meta.hkv, meta.D, meta.B);
    ctx.submit("write kv cache");

    // attention
    // q:[T, hq, D] -> out: [T, hq, D]

    // caller should prepare block_table, positions
    NS::SharedPtr<MTL::Buffer> attention_out = NS::TransferPtr(
        ctx.device()->newBuffer(u64(meta.hq) * meta.D * meta.T * sizeof(f32),
                                MTL::StorageModeShared));
    attention(ctx, pipelines.attention, query.get(), layer_cache, block_table,
              positions, token_to_request, attention_out.get(), meta);
    ctx.submit("paged attention");

    // output projection
    // W_out: [H, hq*D]
    // A*W^T -> [T, H]
    mm_nt(ctx, pipelines.mm_nt, attention_out.get(), W_out, output, meta.T,
          meta.hq * meta.D, meta.H);
    ctx.submit("output projection");
}

} // namespace kernels
