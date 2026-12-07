#pragma once

#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/tensor.hpp"
#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "model/model_spec.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>
namespace model {

struct SamplerOutput {
    // a flatten list of sampled tokens
    std::vector<kv_cache::TokenID> sampled_tokens;
};

struct ModelOutput {
    // raw logits
    // [T, vocab_size]
    // later processed by sampler to get next token
    std::optional<compute::Tensor> logits;
};

struct ModelInput {
    // TODO: optimize dtypes, u64 is unnecessary
    // flatten token ids
    std::vector<u32> input_token_ids;
    // token's position in the request
    std::vector<u32> positions;
    // used to computed scheduled tokens for each request
    // last position = num_scheduled_tokens
    // query_start_loc get query length, could be used in flash attention
    std::vector<u32> query_start_loc;
    // physical slot position in gpu
    // u32::max() slots would require over 800TiB with fp32
    std::vector<u32> slot_mapping;
    // fixed size request block table
    std::vector<kv_cache::BlockID> request_block_table;
};

class ModelInterface {
  public:
    ModelInterface(ModelSpec spec, compute::Backend &backend)
        : _spec(spec), _backend(backend) {}
    virtual ~ModelInterface() = default;
    virtual ModelOutput forward(const ModelInput &model_input,
                                compute::Session &session,
                                kv_cache::KVCacheStorage &kv_cache_storage) = 0;

  protected:
    ModelSpec _spec;
    compute::Backend &_backend;
};

class Sampler {
  public:
    virtual compute::Tensor sample(compute::Session &session,
                                   ModelOutput &model_output) = 0;
    virtual ~Sampler() = default;
};

} // namespace model
