#pragma once

#include "kv_cache/kv_block.hpp"
#include <vector>
namespace model {
struct ModelOutput {
    // a flatten list of sampled tokens
    // v1 doesn't support multiple sampled tokens
    std::vector<kv_cache::TokenID> sampled_tokens;
};
} // namespace model
