#pragma once

#include "kv_cache/kv_block.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>
namespace scheduler {

using RequestID = uint32_t;

struct GenerationConfig {
    // An omitted budget inherits the engine's global budget.
    std::optional<size_t> max_new_tokens = std::nullopt;
    bool enable_thinking = false;
};

enum RequestStatus { RUNNING, WAITING, FINISHED, TERMINATED };

enum class FinishReason { EOS, LENGTH, ABORTED };

struct FinishedRequest {
    RequestID request_id;
    std::vector<kv_cache::TokenID> generated_token_ids;
    FinishReason finish_reason;
};

struct Request {
    RequestID request_id;
    // block tokens can be referenced by
    // block_idx * tokens_per_block, (block_idx+1)*tokens_per_block
    // block itself don't contain any token ids
    std::vector<kv_cache::TokenID> token_ids;

    size_t num_prompt_tokens;
    // how many tokens computed
    size_t num_computed_tokens = 0;
    RequestStatus status = RequestStatus::WAITING;

    // generation config
    GenerationConfig generation_config{};
};

} // namespace scheduler
