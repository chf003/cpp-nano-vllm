#pragma once
#include "attention.hpp"
#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "compute/tensor.hpp"
#include "gather.hpp"
#include "gemm.hpp"
#include "matrix_ops.hpp"
#include "model/model_impls/layers.hpp"
#include "model/model_spec.hpp"
#include "model/model_types.hpp"
#include "model/safe_tensor.hpp"
#include "norm.hpp"
#include "rope.hpp"
#include "scatter.hpp"
#include "swiglu.hpp"
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace model {

struct Qwen3DecoderBlockWeight {
    compute::Tensor weight_norm_1;
    f32 epsilon_1 = 1e-6;
    compute::Tensor weight_norm_2;
    f32 epsilon_2 = 1e-6;
    compute::Tensor weight_qkv;
    // weight_rope should be computed during model initialization
    // compute::Tensor weight_rope;
    compute::Tensor weight_rms_qk;
    compute::Tensor weight_out;
    f32 rms_epsilon_qk = 1e-6;
    compute::Tensor weight_up;
    compute::Tensor weight_down;
};

struct Qwen3ModelWeight {
    // embedding layer
    compute::Tensor weight_embedding;
    // decoder blocks
    std::vector<Qwen3DecoderBlockWeight> decoder_block_weights;
    // final rms norm
    compute::Tensor weight_final_rms_norm;
    f32 rms_epsilon_final_rms_norm = 1e-6;
    // linear output
    compute::Tensor weight_output;

    static Qwen3ModelWeight load_from_weight(SafeTensorReader &loader,
                                             compute::Backend &backend,
                                             const ModelSpec &spec) {
        // Tensor views share storage, so this also fills slices of packed
        // weights.
        auto load_into = [&](const std::string &name, compute::Tensor tensor) {
            if (loader.metadata(name).shape != tensor.shape()) {
                throw std::invalid_argument("Weight shape mismatch: " + name);
            }
            auto values = loader.read_tensor_f32(name);
            tensor.upload<compute::DType::Float32>(values);
        };
        auto load_tensor = [&](const std::string &name) {
            auto tensor = compute::Tensor::empty(
                backend, loader.metadata(name).shape, compute::DType::Float32);
            load_into(name, tensor);
            return tensor;
        };

        auto embedding = load_tensor("model.embed_tokens.weight");
        auto output = embedding;

        const size_t q_dim = size_t{spec.hq} * spec.head_dim;
        const size_t kv_dim = size_t{spec.hkv} * spec.head_dim;
        std::vector<Qwen3DecoderBlockWeight> layers;
        layers.reserve(spec.num_layers);

        for (u32 i = 0; i < spec.num_layers; ++i) {
            const auto prefix = "model.layers." + std::to_string(i) + ".";

            // Pack Q, K, V along the output dimension.
            auto qkv = compute::Tensor::empty(
                backend, {q_dim + 2 * kv_dim, spec.embedding_dim},
                compute::DType::Float32);
            load_into(prefix + "self_attn.q_proj.weight",
                      qkv.narrow(0, 0, q_dim));
            load_into(prefix + "self_attn.k_proj.weight",
                      qkv.narrow(0, q_dim, kv_dim));
            load_into(prefix + "self_attn.v_proj.weight",
                      qkv.narrow(0, q_dim + kv_dim, kv_dim));

            auto qk_norm = compute::Tensor::empty(backend, {2, spec.head_dim},
                                                  compute::DType::Float32);
            load_into(prefix + "self_attn.q_norm.weight", qk_norm.select(0, 0));
            load_into(prefix + "self_attn.k_norm.weight", qk_norm.select(0, 1));

            // SwiGLU expects the gate projection followed by the up projection.
            auto up = compute::Tensor::empty(
                backend, {size_t{2} * spec.mlp_hidden_dim, spec.embedding_dim},
                compute::DType::Float32);
            load_into(prefix + "mlp.gate_proj.weight",
                      up.narrow(0, 0, spec.mlp_hidden_dim));
            load_into(prefix + "mlp.up_proj.weight",
                      up.narrow(0, spec.mlp_hidden_dim, spec.mlp_hidden_dim));

            layers.push_back(Qwen3DecoderBlockWeight{
                .weight_norm_1 = load_tensor(prefix + "input_layernorm.weight"),
                .epsilon_1 = 1e-6,
                .weight_norm_2 =
                    load_tensor(prefix + "post_attention_layernorm.weight"),
                .epsilon_2 = 1e-6,
                .weight_qkv = std::move(qkv),
                .weight_rms_qk = std::move(qk_norm),
                .weight_out = load_tensor(prefix + "self_attn.o_proj.weight"),
                .rms_epsilon_qk = 1e-6,
                .weight_up = std::move(up),
                .weight_down = load_tensor(prefix + "mlp.down_proj.weight"),
            });
        }

        return Qwen3ModelWeight{
            .weight_embedding = std::move(embedding),
            .decoder_block_weights = std::move(layers),
            .weight_final_rms_norm = load_tensor("model.norm.weight"),
            .rms_epsilon_final_rms_norm = 1e-6f,
            .weight_output = std::move(output),
        };
    }
};

struct Qwen3Pipelines final : compute::MetalPipelines {
    // Primitive bundles reference pipeline states owned by the backend cache.
    kernels::EmbedPipelines embed_pipelines;
    kernels::GemmNTPipelines mm_nt;
    kernels::WriteKVCachePipelines write_kv_cache_pipelines;
    kernels::RMSNormPipelines rms_norm_pipelines;
    kernels::RoPEPipelines rope_pipelines;
    kernels::AttentionPipelines attention_pipelines;
    kernels::SiluMulPipelines silu_mul_pipelines;
    kernels::MatrixAddPipelines matrix_add_pipelines;

    // Composite bundles reference the primitive members above.
    kernels::AttentionLayerPipelines attention_layer_pipelines;
    kernels::SwiGLUPipelines mlp_pipelines;

    explicit Qwen3Pipelines(compute::MetalBackend &backend)
        : embed_pipelines{backend.get_pipeline("embed")},
          mm_nt{backend.get_pipeline("mm_nt")},
          write_kv_cache_pipelines{backend.get_pipeline("write_kv_cache")},
          rms_norm_pipelines{backend.get_pipeline("rms_norm")},
          rope_pipelines{backend.get_pipeline("rope")},
          attention_pipelines{backend.get_pipeline("paged_attention")},
          silu_mul_pipelines{backend.get_pipeline("silu_mul")},
          matrix_add_pipelines{backend.get_pipeline("matrix_add")},
          attention_layer_pipelines{mm_nt, write_kv_cache_pipelines,
                                    rms_norm_pipelines, rope_pipelines,
                                    attention_pipelines},
          mlp_pipelines{mm_nt, silu_mul_pipelines} {}

    Qwen3Pipelines(const Qwen3Pipelines &) = delete;
    Qwen3Pipelines &operator=(const Qwen3Pipelines &) = delete;
    Qwen3Pipelines(Qwen3Pipelines &&) = delete;
    Qwen3Pipelines &operator=(Qwen3Pipelines &&) = delete;
};

class Qwen3Model : public ModelInterface {
  public:
    Qwen3Model(ModelSpec spec, compute::Backend &backend,
               Qwen3ModelWeight weights);

    ModelOutput forward(const ModelInput &input, compute::Session &session,
                        kv_cache::KVCacheStorage &cache) override;

    static void load_pipelines(compute::MetalBackend &backend) {
        backend.preload_pipelines(std::make_unique<Qwen3Pipelines>(backend));
    }

  private:
    EmbeddingLayer embedding_layer;
    std::vector<DecoderBlock> decoder_blocks;
    RMSNormLayer final_norm;
    LinearLayer output_layer;
    u32 vocab_size;
    u32 embedding_dim;
    u32 head_dim;
    u32 hq, hkv;
    u32 mlp_hidden_dim;
    u32 num_layers;
    u32 tokens_per_block;
    u32 max_blocks;
};

} // namespace model
