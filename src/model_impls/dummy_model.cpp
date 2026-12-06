#include "model/model_impls/dummy_model.hpp"
#include "compute/backend.hpp"
#include "kv_cache/kv_block.hpp"
#include "model/model_spec.hpp"
#include "model/model_types.hpp"
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace model {

DummyModel::DummyModel(ModelSpec spec, compute::Backend &backend)
    : ModelInterface(spec, backend) {
    // TODO: add dummy layers
}

ModelOutput DummyModel::forward(const ModelInput &model_input,
                                compute::Session &session,
                                kv_cache::KVCacheStorage &kv_cache_storage) {
    // write dummy kv to kv storage

    // return dummy model output
    std::vector<kv_cache::TokenID> sampled_token_ids(
        model_input.query_start_loc.size() - 1);
    for (size_t i = 0; i < model_input.query_start_loc.size() - 1; i++) {
        // one token per request
        // dummy produces last token_id + 1
        kv_cache::TokenID sampled_token =
            model_input
                .input_token_ids[model_input.query_start_loc[i + 1] - 1] +
            1;
        sampled_token_ids[i] = sampled_token;
    }

    // TODO sync downloading sampled token_ids from gpu

    // return ModelOutput{.sampled_tokens = std::move(sampled_token_ids)};
    throw std::runtime_error("unimplemented");
}

} // namespace model
