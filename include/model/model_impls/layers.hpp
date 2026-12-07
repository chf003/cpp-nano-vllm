#pragma once

#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/tensor.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace kernels {
struct EmbedPipelines;
struct AttentionLayerPipelines;
struct GemmNTPipelines;
struct RMSNormPipelines;
struct SwiGLUPipelines;
} // namespace kernels

namespace model {

//  input token_ids: [T] -> output embeddings: [T, H]
class EmbeddingLayer {
  public:
    EmbeddingLayer(compute::Tensor weight_embedding, u32 vocab_size,
                   u32 hidden_dimension)
        : weight_embedding(std::move(weight_embedding)), vocab_size(vocab_size),
          hidden_dimension(hidden_dimension) {
        if (vocab_size == 0 || hidden_dimension == 0) {
            throw std::invalid_argument(
                "vocab size or hidden dimension must not be 0");
        }

        if (this->weight_embedding.ndim() != 2 ||
            this->weight_embedding.size(0) != vocab_size ||
            this->weight_embedding.size(1) != hidden_dimension) {
            throw std::invalid_argument("Embedding weight shape mismatch");
        }
        if (this->weight_embedding.dtype() != compute::DType::Float32 ||
            !this->weight_embedding.is_continuous()) {
            throw std::invalid_argument(
                "Expected continuous Float32 embedding weights");
        }
    }
    compute::Tensor forward(compute::Session &session, compute::Tensor &input);

  private:
    // [num_total_token, H]
    compute::Tensor weight_embedding;
    u32 vocab_size;
    u32 hidden_dimension;
};

// [T, input_dim] -> [T, output_dim]
class LinearLayer {
  public:
    LinearLayer(compute::Tensor weight_linear, u32 input_dim, u32 output_dim)
        : weight_linear(std::move(weight_linear)), input_dim(input_dim),
          output_dim(output_dim) {
        if (input_dim == 0 || output_dim == 0) {
            throw std::invalid_argument(
                "Linear layer input output dim must >0");
        }

        if (this->weight_linear.ndim() != 2 ||
            this->weight_linear.size(0) != output_dim ||
            this->weight_linear.size(1) != input_dim) {
            throw std::invalid_argument("Linear weight shape mismatch");
        }
        if (this->weight_linear.dtype() != compute::DType::Float32 ||
            !this->weight_linear.is_continuous()) {
            throw std::invalid_argument(
                "Expected continuous Float32 linear weights");
        }
    }
    compute::Tensor forward(compute::Session &session, compute::Tensor &input);

  private:
    // [output_dim, input_dim]
    compute::Tensor weight_linear;
    u32 input_dim;
    u32 output_dim;
};

// input: [T,D]
// weight: [D]
// output: [T, D]
class RMSNormLayer {
  public:
    RMSNormLayer(compute::Tensor weight_norm, f32 epsilon, u32 hidden_dim)
        : weight_norm(std::move(weight_norm)), epsilon(epsilon),
          hidden_dim(hidden_dim) {
        if (hidden_dim == 0 || !std::isfinite(epsilon) || epsilon <= 0) {
            throw std::invalid_argument("Invalid RMSNorm dimension or epsilon");
        }
        if (this->weight_norm.ndim() != 1 ||
            this->weight_norm.size(0) != hidden_dim) {
            throw std::invalid_argument("RMS weight shape mismatch");
        }
        if (this->weight_norm.dtype() != compute::DType::Float32 ||
            !this->weight_norm.is_continuous()) {
            throw std::invalid_argument(
                "Expected continuous Float32 RMS weights");
        }
    }
    compute::Tensor forward(compute::Session &session, compute::Tensor &input);

  private:
    compute::Tensor weight_norm;
    f32 epsilon;
    u32 hidden_dim;
};

// TODO: separate into rms norm, rope, attention, mlp
// input: [T: H] -> qkv, norm, rope, write kv cache, paged attention, mlp
// output: [T: D]
class AttentionLayer {
  public:
    AttentionLayer(compute::Tensor weight_qkv, compute::Tensor weight_rope,
                   compute::Tensor weight_rms, compute::Tensor weight_out,
                   float rms_epsilon, u32 D, u32 B, u32 H, u32 hq, u32 hkv,
                   u32 max_blocks)
        : weight_qkv(std::move(weight_qkv)),
          weight_rope(std::move(weight_rope)),
          weight_rms(std::move(weight_rms)), rms_epsilon(rms_epsilon),
          weight_out(std::move(weight_out)), D(D), hq(hq), hkv(hkv), B(B), H(H),
          max_blocks(max_blocks) {
        // weight validations
        if (D == 0 || B == 0 || H == 0 || hq == 0 || hkv == 0 ||
            hq % hkv != 0 || max_blocks == 0) {
            throw std::invalid_argument("attention dimensions mismatch");
        }
        if (!std::isfinite(rms_epsilon) || rms_epsilon <= 0) {
            throw std::invalid_argument(
                "RMS epsilon must be finite and positive");
        }
        const u64 weight_qkv_dim0 = u64(hq) * D + u64(hkv) * 2 * D;
        if (this->weight_qkv.ndim() != 2 ||
            this->weight_qkv.size(0) != weight_qkv_dim0 ||
            this->weight_qkv.size(1) != H ||
            this->weight_qkv.dtype() != compute::DType::Float32) {
            throw std::invalid_argument("weight qkv shape or dtype mismatch");
        }
        if (this->weight_rope.ndim() != 1 ||
            this->weight_rope.size(0) != D / 2 ||
            this->weight_rope.dtype() != compute::DType::Float32) {
            throw std::invalid_argument("weight rope shape or dtype mismatch");
        }
        if (this->weight_rms.ndim() != 2 || this->weight_rms.size(0) != 2 ||
            this->weight_rms.size(1) != D ||
            this->weight_rms.dtype() != compute::DType::Float32) {
            throw std::invalid_argument("weight rms shape or dtype mismatch");
        }
        if (this->weight_out.ndim() != 2 || this->weight_out.size(0) != H ||
            this->weight_out.size(1) != u64(hq) * D ||
            this->weight_out.dtype() != compute::DType::Float32) {
            throw std::invalid_argument(
                "weight output shape or dtype mismatch");
        }
        if (!this->weight_qkv.is_continuous() ||
            !this->weight_rope.is_continuous() ||
            !this->weight_rms.is_continuous() ||
            !this->weight_out.is_continuous()) {
            throw std::invalid_argument("Attention weights must be continuous");
        }
    }

    compute::Tensor forward(compute::Session &session, compute::Tensor &input,
                            compute::Tensor &layer_cache,
                            compute::Tensor &slot_mapping,
                            compute::Tensor &positions,
                            compute::Tensor &block_table,
                            compute::Tensor &token_to_request);

  private:
    // weight loader should be responsible to pack q,k,v weights
    compute::Tensor weight_qkv;
    compute::Tensor weight_rope;
    compute::Tensor weight_rms;
    float rms_epsilon;
    compute::Tensor weight_out;
    u32 D;
    u32 hq;
    u32 hkv;
    u32 B;
    u32 H;
    u32 max_blocks;
};

// input: [T: D] -> [T:2*I] -> output:[T:D]
class MLPLayer {
  public:
    MLPLayer(compute::Tensor weight_up, compute::Tensor weight_down, u32 hidden,
             u32 input_dim)
        : weight_up(std::move(weight_up)), weight_down(std::move(weight_down)),
          hidden(hidden), input_dim(input_dim) {
        if (input_dim == 0 || hidden == 0 ||
            hidden > std::numeric_limits<u32>::max() / 2) {
            throw std::invalid_argument("Invalid MLP dimensions");
        }
        if (this->weight_up.ndim() != 2 ||
            this->weight_up.size(0) != 2 * hidden ||
            this->weight_up.size(1) != input_dim ||
            this->weight_down.ndim() != 2 ||
            this->weight_down.size(0) != input_dim ||
            this->weight_down.size(1) != hidden) {
            throw std::invalid_argument("MLP weight shape mismatch");
        }
        if (this->weight_up.dtype() != compute::DType::Float32 ||
            this->weight_down.dtype() != compute::DType::Float32 ||
            !this->weight_up.is_continuous() ||
            !this->weight_down.is_continuous()) {
            throw std::invalid_argument(
                "Expected continuous Float32 MLP weights");
        }
    }
    compute::Tensor forward(compute::Session &session, compute::Tensor &input);

  private:
    // [W_gate, W_up] = [2*I, D]
    compute::Tensor weight_up;
    // [D, I]
    compute::Tensor weight_down;
    u32 hidden;
    u32 input_dim;
};

// input -> attention -> mlp -> output
// input: [T, H]
// output: [T, H]
class DecoderBlock {
  public:
    DecoderBlock(compute::Tensor weight_norm_1, f32 epsilon_1,
                 compute::Tensor weight_norm_2, f32 epsilon_2,
                 compute::Tensor weight_qkv, compute::Tensor weight_rope,
                 compute::Tensor weight_rms_qk, compute::Tensor weight_out,
                 float rms_epsilon_qk, compute::Tensor weight_up,
                 compute::Tensor weight_down, u32 mlp_hidden, u32 input_dim,
                 u32 D, u32 B, u32 hq, u32 hkv, u32 max_blocks)
        : norm1(std::move(weight_norm_1), epsilon_1, input_dim),
          attention_layer(std::move(weight_qkv), std::move(weight_rope),
                          std::move(weight_rms_qk), std::move(weight_out),
                          rms_epsilon_qk, D, B, input_dim, hq, hkv, max_blocks),
          norm2(std::move(weight_norm_2), epsilon_2, input_dim),
          mlp_layer(std::move(weight_up), std::move(weight_down), mlp_hidden,
                    input_dim) {}
    compute::Tensor forward(compute::Session &session, compute::Tensor &input,
                            compute::Tensor layer_cache,
                            compute::Tensor &slot_mapping,
                            compute::Tensor &positions,
                            compute::Tensor &block_table,
                            compute::Tensor &token_to_request);

  private:
    RMSNormLayer norm1;
    AttentionLayer attention_layer;
    RMSNormLayer norm2;
    MLPLayer mlp_layer;
};

// input: [T, H], target_index: [R]
// output: [R, H], select only request last token's logit
compute::Tensor gather(compute::Session &session, compute::Tensor input,
                       compute::Tensor target_index);

} // namespace model
