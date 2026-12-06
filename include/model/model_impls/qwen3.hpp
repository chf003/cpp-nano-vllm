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
#include "norm.hpp"
#include "rope.hpp"
#include "scatter.hpp"
#include "swiglu.hpp"
#include <memory>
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
    f32 rms_epsilon_final_rms_norm;
    // linear output
    compute::Tensor weight_output;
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
    Qwen3Model(ModelSpec spec, compute::Backend &backend, u32 tokens_per_block,
               u32 max_blocks, Qwen3ModelWeight weights,
               u32 vocab_size = 151936, u32 embedding_dim = 1024,
               u32 head_dim = 128, u32 hq = 16, u32 hkv = 8,
               u32 mlp_hidden_dim = 3072, u32 num_layers = 28,
               u32 rope_theta = 1000000);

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
