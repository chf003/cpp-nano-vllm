#pragma once

#include "kv_cache/kv_block.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>
namespace scheduler {

using RequestID = uint32_t;
struct Request {
    RequestID request_id;
    // block tokens can be referenced by
    // block_idx * tokens_per_block, (block_idx+1)*tokens_per_block
    // block itself don't contain any token ids
    std::vector<kv_cache::TokenID> token_ids;
    // how many tokens computed
    size_t num_computed_tokens = 0;

    bool operator==(const Request &other) const = default;
};

} // namespace scheduler

template <> struct std::hash<scheduler::Request> {
    std::size_t operator()(const scheduler::Request &request) const noexcept {
        std::size_t hash_id = std::hash<size_t>{}(request.request_id);
        return hash_id;
    }
};
