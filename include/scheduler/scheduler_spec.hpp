#pragma once

#include "kv_cache/kv_block.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace YAML {
class Node;
}

namespace scheduler {

enum SchedulerPolicy {
    FCFS,
    PRIORITY,
};

inline SchedulerPolicy scheduler_policy_from_string(std::string_view policy) {
    // to lower case

    if (policy == "fcfs") {

        return SchedulerPolicy::FCFS;
    } else if (policy == "priority") {

        return SchedulerPolicy::PRIORITY;
    }

    throw std::invalid_argument("scheduler policy not supported");
}

struct SchedulerSpec {
    size_t max_num_batch_tokens = 512;
    size_t max_num_running_reqs = 16;
    size_t max_chunked_prefill_tokens = 256;

    // Maximum total tokens (prompt + generated), set by the engine.
    // min(model_max_seq_len, (num_cache_blocks - 1) * tokens_per_block)
    size_t max_seq_len = 0;

    // eos tokens, used to check if request should finish
    std::optional<kv_cache::TokenID> eos_token_id;

    // Set by the engine from global_max_new_tokens.
    size_t max_new_tokens = 256;

    static SchedulerSpec from_yaml(const YAML::Node &node);
    void validate() {
        if (max_num_batch_tokens == 0) {
            throw std::invalid_argument("batch token budget must >0");
        }
        if (max_num_running_reqs == 0) {
            throw std::invalid_argument("running queue length must >0");
        }
        if (max_chunked_prefill_tokens == 0) {
            throw std::invalid_argument("chunked prefill length must >0");
        }
        if (max_seq_len == 0) {
            throw std::runtime_error("failed to set max model sequence length");
        }
        if (max_new_tokens == 0) {
            throw std::invalid_argument("max_new_tokens must be positive");
        }
    }
};

} // namespace scheduler
