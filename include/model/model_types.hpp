#pragma once

#include "compute/backend.hpp"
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

struct ModelOutput {
    // a flatten list of sampled tokens
    // v1 doesn't support multiple sampled tokens
    std::vector<kv_cache::TokenID> sampled_tokens;
};

struct ModelInput {
    // TODO: optimize dtypes, u64 is unnecessary
    // flatten token ids
    std::vector<uint32_t> input_token_ids;
    // token's position in the request
    std::vector<uint64_t> positions;
    // used to computed scheduled tokens for each request
    // last position be num_scheduled_tokens
    std::vector<uint64_t> query_start_loc;
    // physical slot position in gpu
    std::vector<uint64_t> slot_mapping;
    // fixed size request block table
    std::vector<std::vector<std::optional<kv_cache::BlockID>>>
        request_block_table;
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

} // namespace model
