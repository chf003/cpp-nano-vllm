#include "model/model_impls/layers.hpp"
#include "common.hpp"
#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "copy_buffer.hpp"
#include "gather.hpp"
#include "gemm.hpp"
#include "model/model_impls/qwen3.hpp"
#include <Metal/MTLBuffer.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace model {

compute::Tensor EmbeddingLayer::forward(compute::Session &session,
                                        compute::Tensor &input) {
    // Input [T], with token IDs already checked by the caller.
    if (input.ndim() != 1) {
        throw std::invalid_argument("Expected token IDs with shape [T]");
    }
    if (input.size(0) == 0 || input.size(0) > std::numeric_limits<u32>::max()) {
        throw std::invalid_argument("Token count must fit a positive uint32");
    }
    const u32 T = static_cast<u32>(input.size(0));
    if (input.dtype() != compute::DType::Uint32) {
        throw std::invalid_argument("Input dtype mismatch");
    }
    if (!input.is_continuous()) {
        throw std::invalid_argument("Input tensor must be continuous");
    }

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto &metal_session =
        compute::cast_as_subclass<compute::Session, compute::MetalSession>(
            session);
    auto &pipelines =
        compute::cast_as_subclass<compute::MetalPipelines, Qwen3Pipelines>(
            metal_session.backend().get_preload_pipelines());

    auto &input_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            input.data());
    auto &weight_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_embedding.data());
    auto out =
        compute::Tensor::empty(metal_session.backend(), {T, hidden_dimension},
                               compute::DType::Float32);
    auto &out_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            out.data());

    auto ctx = metal_session.op_context();
    kernels::embed(ctx, pipelines.embed_pipelines,
                   {&input_buffer.data(), input.byte_offset()},
                   {&weight_buffer.data(), weight_embedding.byte_offset()},
                   &out_buffer.data(), vocab_size, hidden_dimension, T);
    ctx.submit("Embedding layer");
    return out;
}

compute::Tensor LinearLayer::forward(compute::Session &session,
                                     compute::Tensor &input) {
    if (input.ndim() != 2 || input.size(1) != input_dim) {
        throw std::invalid_argument("Expected input with shape [T, input_dim]");
    }
    if (input.size(0) == 0 || input.size(0) > std::numeric_limits<u32>::max()) {
        throw std::invalid_argument("Token count must fit a positive uint32");
    }
    const u32 T = static_cast<u32>(input.size(0));
    if (input.dtype() != compute::DType::Float32) {
        throw std::invalid_argument("Input dtype mismatch");
    }
    if (!input.is_continuous()) {
        throw std::invalid_argument("Input tensor must be continuous");
    }

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto &metal_session =
        compute::cast_as_subclass<compute::Session, compute::MetalSession>(
            session);
    auto &pipelines =
        compute::cast_as_subclass<compute::MetalPipelines, Qwen3Pipelines>(
            metal_session.backend().get_preload_pipelines());

    auto &input_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            input.data());
    auto &weight_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_linear.data());
    auto out = compute::Tensor::empty(metal_session.backend(), {T, output_dim},
                                      compute::DType::Float32);
    auto &out_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            out.data());

    auto ctx = metal_session.op_context();
    kernels::mm_nt(ctx, pipelines.mm_nt,
                   {&input_buffer.data(), input.byte_offset()},
                   {&weight_buffer.data(), weight_linear.byte_offset()},
                   &out_buffer.data(), T, input_dim, output_dim);
    ctx.submit("Linear layer");
    return out;
}

compute::Tensor RMSNormLayer::forward(compute::Session &session,
                                      compute::Tensor &input) {
    if (input.ndim() != 2 || input.size(1) != hidden_dim) {
        throw std::invalid_argument(
            "Expected input with shape [T, hidden_dim]");
    }
    if (input.size(0) == 0 || input.size(0) > std::numeric_limits<u32>::max()) {
        throw std::invalid_argument("Token count must fit a positive uint32");
    }
    const u32 T = static_cast<u32>(input.size(0));
    if (input.dtype() != compute::DType::Float32) {
        throw std::invalid_argument("Input dtype mismatch");
    }
    if (!input.is_continuous()) {
        throw std::invalid_argument("Input tensor must be continuous");
    }

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto &metal_session =
        compute::cast_as_subclass<compute::Session, compute::MetalSession>(
            session);
    auto &pipelines =
        compute::cast_as_subclass<compute::MetalPipelines, Qwen3Pipelines>(
            metal_session.backend().get_preload_pipelines());

    auto &input_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            input.data());
    auto &weight_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_norm.data());
    auto out = compute::Tensor::empty(metal_session.backend(), {T, hidden_dim},
                                      compute::DType::Float32);
    auto &out_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            out.data());

    auto ctx = metal_session.op_context();
    // RMSNorm writes in place, so copy into independent output storage first.
    kernels::copyBuffer(ctx, {&input_buffer.data(), input.byte_offset()},
                        &out_buffer.data(), input.nbytes());
    kernels::rms_norm(ctx, pipelines.rms_norm_pipelines, &out_buffer.data(),
                      {&weight_buffer.data(), weight_norm.byte_offset()},
                      epsilon, T, hidden_dim);
    ctx.submit("RMSNorm layer");
    return out;
}

compute::Tensor AttentionLayer::forward(compute::Session &session,
                                        compute::Tensor &input,
                                        compute::Tensor &layer_cache,
                                        compute::Tensor &slot_mapping,
                                        compute::Tensor &positions,
                                        compute::Tensor &block_table,
                                        compute::Tensor &token_to_request) {
    if (input.ndim() != 2 || input.size(1) != H) {
        throw std::invalid_argument("Expected input with shape [T, H]");
    }
    if (input.size(0) == 0 || input.size(0) > std::numeric_limits<u32>::max()) {
        throw std::invalid_argument("Token count must fit a positive uint32");
    }
    if (!input.is_continuous() || input.dtype() != compute::DType::Float32) {
        throw std::invalid_argument("Input must be continuous f32");
    }

    const u32 T = static_cast<u32>(input.size(0));
    kernels::AttentionMetaData meta{
        .hq = hq,
        .hkv = hkv,
        .T = T,
        .D = D,
        .H = H,
        .B = B,
        .max_blocks = max_blocks,
        .attention_Tile = D < 32 ? D : 32,
    };

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto &metal_session =
        compute::cast_as_subclass<compute::Session, compute::MetalSession>(
            session);
    auto &pipelines =
        compute::cast_as_subclass<compute::MetalPipelines, Qwen3Pipelines>(
            metal_session.backend().get_preload_pipelines());

    auto &input_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            input.data());
    auto &qkv_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_qkv.data());
    auto &rope_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_rope.data());
    auto &rms_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_rms.data());
    auto &projection_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_out.data());
    auto &cache_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            layer_cache.data());
    auto &slots_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            slot_mapping.data());
    auto &positions_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            positions.data());
    auto &blocks_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            block_table.data());
    auto &requests_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            token_to_request.data());
    auto out = compute::Tensor::empty(metal_session.backend(), {meta.T, meta.H},
                                      compute::DType::Float32);
    auto &out_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            out.data());

    auto ctx = metal_session.op_context();
    kernels::attention_layer(
        ctx, pipelines.attention_layer_pipelines, meta,
        {&input_buffer.data(), input.byte_offset()},
        {&qkv_buffer.data(), weight_qkv.byte_offset()},
        {&cache_buffer.data(), layer_cache.byte_offset()},
        {&slots_buffer.data(), slot_mapping.byte_offset()},
        {&rope_buffer.data(), weight_rope.byte_offset()},
        {&positions_buffer.data(), positions.byte_offset()},
        {&rms_buffer.data(), weight_rms.byte_offset()}, rms_epsilon,
        {&blocks_buffer.data(), block_table.byte_offset()},
        {&requests_buffer.data(), token_to_request.byte_offset()},
        {&projection_buffer.data(), weight_out.byte_offset()},
        &out_buffer.data());
    ctx.submit("Attention layer");
    return out;
}

compute::Tensor MLPLayer::forward(compute::Session &session,
                                  compute::Tensor &input) {
    if (input.ndim() != 2 || input.size(1) != input_dim) {
        throw std::invalid_argument("Expected input with shape [T, input_dim]");
    }
    if (input.size(0) == 0 || input.size(0) > std::numeric_limits<u32>::max()) {
        throw std::invalid_argument("Token count must fit a positive uint32");
    }
    const u32 T = static_cast<u32>(input.size(0));
    if (input.dtype() != compute::DType::Float32) {
        throw std::invalid_argument("Input dtype mismatch");
    }
    if (!input.is_continuous()) {
        throw std::invalid_argument("Input tensor must be continuous");
    }

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto &metal_session =
        compute::cast_as_subclass<compute::Session, compute::MetalSession>(
            session);
    auto &pipelines =
        compute::cast_as_subclass<compute::MetalPipelines, Qwen3Pipelines>(
            metal_session.backend().get_preload_pipelines());

    auto &input_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            input.data());
    auto &up_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_up.data());
    auto &down_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            weight_down.data());
    auto out = compute::Tensor::empty(metal_session.backend(), {T, input_dim},
                                      compute::DType::Float32);
    auto &out_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            out.data());

    auto ctx = metal_session.op_context();
    // SwiGLU writes its down projection into X; preserve the caller's input.
    kernels::copyBuffer(ctx, {&input_buffer.data(), input.byte_offset()},
                        &out_buffer.data(), input.nbytes());
    kernels::swiglu(ctx, pipelines.mlp_pipelines, &out_buffer.data(),
                    {&up_buffer.data(), weight_up.byte_offset()},
                    {&down_buffer.data(), weight_down.byte_offset()}, T,
                    input_dim, hidden);
    ctx.submit("MLP layer");
    return out;
}

compute::Tensor DecoderBlock::forward(compute::Session &session,
                                      compute::Tensor &input,
                                      compute::Tensor layer_cache,
                                      compute::Tensor &slot_mapping,
                                      compute::Tensor &positions,
                                      compute::Tensor &block_table,
                                      compute::Tensor &token_to_request) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto &metal_session =
        compute::cast_as_subclass<compute::Session, compute::MetalSession>(
            session);
    auto &pipelines =
        compute::cast_as_subclass<compute::MetalPipelines, Qwen3Pipelines>(
            metal_session.backend().get_preload_pipelines());

    // First branch: input + attention(norm1(input)).
    auto normalized = norm1.forward(session, input);
    auto attended =
        attention_layer.forward(session, normalized, layer_cache, slot_mapping,
                                positions, block_table, token_to_request);
    const u32 T = static_cast<u32>(input.size(0));
    const u32 H = static_cast<u32>(input.size(1));
    auto residual = compute::Tensor::empty(metal_session.backend(), {T, H},
                                           compute::DType::Float32);
    auto &input_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            input.data());
    auto &attention_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            attended.data());
    auto &residual_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            residual.data());

    auto ctx = metal_session.op_context();
    kernels::matrix_add(ctx, pipelines.matrix_add_pipelines,
                        {&input_buffer.data(), input.byte_offset()},
                        {&attention_buffer.data(), attended.byte_offset()},
                        &residual_buffer.data(), 1.0f, 1.0f, T, H);
    ctx.submit("Attention residual");

    // Second branch: residual + mlp(norm2(residual)).
    auto normalized_residual = norm2.forward(session, residual);
    auto mlp_output = mlp_layer.forward(session, normalized_residual);
    auto out = compute::Tensor::empty(metal_session.backend(), {T, H},
                                      compute::DType::Float32);
    auto &mlp_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            mlp_output.data());
    auto &out_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            out.data());

    kernels::matrix_add(ctx, pipelines.matrix_add_pipelines,
                        {&residual_buffer.data(), residual.byte_offset()},
                        {&mlp_buffer.data(), mlp_output.byte_offset()},
                        &out_buffer.data(), 1.0f, 1.0f, T, H);
    ctx.submit("MLP residual");
    return out;
}

compute::Tensor gather(compute::Session &session, compute::Tensor input,
                       compute::Tensor target_index) {
    if (!input.is_continuous() || !target_index.is_continuous() ||
        input.ndim() != 2 || target_index.ndim() != 1 ||
        input.dtype() != compute::DType::Float32 ||
        target_index.dtype() != compute::DType::Uint32) {
        throw std::invalid_argument("invalid input");
    }
    u32 T = input.size(0);
    u32 H = input.size(1);
    u32 R = target_index.size(0);
    if (T == 0 || H == 0 || R == 0 || R > T) {
        throw std::invalid_argument("invalid input shape");
    }
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto &metal_session =
        compute::cast_as_subclass<compute::Session, compute::MetalSession>(
            session);
    auto &pipelines =
        compute::cast_as_subclass<compute::MetalPipelines, Qwen3Pipelines>(
            metal_session.backend().get_preload_pipelines());

    auto ctx = metal_session.op_context();

    compute::MetalBuffer &input_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            input.data());
    compute::MetalBuffer &target_index_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            target_index.data());

    compute::Tensor output = compute::Tensor::empty(
        metal_session.backend(), {R, H}, compute::DType::Float32);
    compute::MetalBuffer &output_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            output.data());

    kernels::embed(ctx, pipelines.embed_pipelines,
                   {&target_index_buffer.data(), target_index.byte_offset()},
                   {&input_buffer.data(), input.byte_offset()},
                   &output_buffer.data(), T, H, R);
    ctx.submit("gather last token logits");
    return std::move(output);
}

} // namespace model
