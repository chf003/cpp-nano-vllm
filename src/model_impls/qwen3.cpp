#include "model/model_impls/qwen3.hpp"
#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "compute/tensor.hpp"
#include "model/model_impls/layers.hpp"
#include "model/model_types.hpp"
#include "rope.hpp"
#include <cstddef>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <vector>

namespace model {

std::vector<DecoderBlock>
construct_decoder_layers(Qwen3ModelWeight weights, compute::Backend &backend,
                         u32 num_layers, u32 rope_theta, u32 embedding_dim,
                         u32 head_dim, u32 hq, u32 hkv, u32 mlp_hidden_dim,
                         u32 tokens_per_block, u32 max_blocks) {
    if (weights.decoder_block_weights.size() != num_layers) {
        throw std::invalid_argument("decoder layer size mismatch");
    }
    std::vector<DecoderBlock> decoder_layers;
    decoder_layers.reserve(num_layers);

    // construct rope weight
    std::vector<f32> raw_weight_rope =
        kernels::compute_rope_weights_cpu(rope_theta, head_dim);
    auto weight_rope = compute::Tensor::empty(backend, {head_dim / 2},
                                              compute::DType::Float32);
    weight_rope.upload<compute::DType::Float32>(raw_weight_rope);

    for (u32 idx = 0; idx < num_layers; idx++) {
        auto layer_weight = weights.decoder_block_weights[idx];
        DecoderBlock layer = DecoderBlock(
            layer_weight.weight_norm_1, layer_weight.epsilon_1,
            layer_weight.weight_norm_2, layer_weight.epsilon_2,
            layer_weight.weight_qkv, weight_rope, layer_weight.weight_rms_qk,
            layer_weight.weight_out, layer_weight.rms_epsilon_qk,
            layer_weight.weight_up, layer_weight.weight_down, mlp_hidden_dim,
            embedding_dim, head_dim, tokens_per_block, hq, hkv, max_blocks);

        decoder_layers.push_back(std::move(layer));
    }
    return std::move(decoder_layers);
}

// TODO: move the dimension configs into spec and derive from model name
Qwen3Model::Qwen3Model(ModelSpec spec, compute::Backend &backend,
                       u32 tokens_per_block, u32 max_blocks,
                       Qwen3ModelWeight weights, u32 vocab_size,
                       u32 embedding_dim, u32 head_dim, u32 hq, u32 hkv,
                       u32 mlp_hidden_dim, u32 num_layers, u32 rope_theta)
    : ModelInterface(spec, backend),
      embedding_layer(
          EmbeddingLayer(weights.weight_embedding, vocab_size, embedding_dim)),
      decoder_blocks(construct_decoder_layers(
          weights, backend, num_layers, rope_theta, embedding_dim, head_dim, hq,
          hkv, mlp_hidden_dim, tokens_per_block, max_blocks)),
      final_norm(RMSNormLayer(weights.weight_final_rms_norm,
                              weights.rms_epsilon_final_rms_norm,
                              embedding_dim)),
      output_layer(
          LinearLayer(weights.weight_output, embedding_dim, vocab_size)),
      vocab_size(vocab_size), embedding_dim(embedding_dim), head_dim(head_dim),
      hq(hq), hkv(hkv), mlp_hidden_dim(mlp_hidden_dim), max_blocks(max_blocks),
      tokens_per_block(tokens_per_block), num_layers(num_layers) {}

ModelOutput Qwen3Model::forward(const ModelInput &input,
                                compute::Session &session,
                                kv_cache::KVCacheStorage &cache) {

    // preocess input ids, save in tensor
    compute::Tensor input_ids = compute::Tensor::empty(
        _backend, {input.input_token_ids.size()}, compute::DType::Uint32);
    input_ids.upload<compute::DType::Uint32>(std::span{input.input_token_ids});

    // embedding
    compute::Tensor embeddings = embedding_layer.forward(session, input_ids);

    // construct positions, block tables for attention
    compute::Tensor positions = compute::Tensor::empty(
        _backend, {input.positions.size()}, compute::DType::Uint32);
    positions.upload<compute::DType::Uint32>(std::span{input.positions});

    compute::Tensor block_table = compute::Tensor::empty(
        _backend, {input.query_start_loc.size() - 1, max_blocks},
        compute::DType::Uint32);
    block_table.upload<compute::DType::Uint32>(
        std::span{input.request_block_table});

    compute::Tensor slot_mapping = compute::Tensor::empty(
        _backend, {input.slot_mapping.size()}, compute::DType::Uint32);
    slot_mapping.upload<compute::DType::Uint32>(std::span{input.slot_mapping});

    // construct token to request_id
    compute::Tensor token_to_request = compute::Tensor::empty(
        _backend, {input.input_token_ids.size()}, compute::DType::Uint32);
    std::vector<u32> tokens_to_request_mapping(input.input_token_ids.size());
    for (u32 r = 0; r < input.query_start_loc.size() - 1; r++) {
        std::fill(tokens_to_request_mapping.begin() + input.query_start_loc[r],
                  tokens_to_request_mapping.begin() +
                      input.query_start_loc[r + 1],
                  r);
    }
    token_to_request.upload<compute::DType::Uint32>(tokens_to_request_mapping);
    // decoder blocks
    for (u32 idx = 0; idx < num_layers; idx++) {
        // get layer cache
        compute::Tensor layer_cache = cache.get_layer(idx);
        embeddings = decoder_blocks[idx].forward(
            session, embeddings, layer_cache, slot_mapping, positions,
            block_table, token_to_request);
    }

    // post process
    // only output request last token's logit
    // reuse gather kernel
    compute::Tensor last_token_idx = compute::Tensor::empty(
        _backend, {input.query_start_loc.size() - 1}, compute::DType::Uint32);
    std::vector<u32> request_last_token_idx =
        std::vector<u32>(input.query_start_loc.size() - 1);
    for (u32 i = 0; i < input.query_start_loc.size() - 1; i++) {
        request_last_token_idx[i] = input.query_start_loc[i + 1] - 1;
    }
    last_token_idx.upload<compute::DType::Uint32>(
        std::span{request_last_token_idx});
    embeddings = gather(session, embeddings, last_token_idx);

    // final rms norm
    // [R, H] -> [R, H]
    embeddings = final_norm.forward(session, embeddings);

    // output layer
    // [R, H] -> [R, vocab_size]
    compute::Tensor out = output_layer.forward(session, embeddings);
    return ModelOutput{std::move(out)};
}

} // namespace model
