#pragma once

#include "kv_cache/kv_block.hpp"
#include <vector>
namespace model {
struct ModelOutput {
    std::vector<kv_cache::TokenID> sampled_tokens;
};
} // namespace model
