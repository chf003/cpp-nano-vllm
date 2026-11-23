#include "scheduler/scheduler.hpp"
#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler_spec.hpp"
#include <algorithm>
#include <cstddef>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

namespace scheduler {

Scheduler::Scheduler(kv_cache::KVCacheManager &kv_cache_manager,
                     SchedulerSpec spec)
    : _kv_cache_manager(kv_cache_manager), _spec(spec) {}

bool Scheduler::add_request(Request request) {
    // new request adds to waiting queue
    // use std::move(request) to avoid copy

    // check if request size exceeds cache size
    if (request.num_prompt_tokens >= _kv_cache_manager.max_cache_tokens() ||
        request.num_prompt_tokens == 0 ||
        request.num_prompt_tokens != request.token_ids.size()) {
        return false;
    }

    _waiting.push_back(std::move(request));
    return true;
}

ScheduledRequest
Scheduler::create_scheduled_request(const Request &request,
                                    size_t num_scheduled_tokens) const {
    std::optional<std::span<kv_cache::BlockID>> block_ids =
        _kv_cache_manager.request_blocks(request);
    if (!block_ids.has_value()) {
        // not always necessary, reserve will always add new request to map
        // requests in running queue is assured to already exist in
        // request:block map
        throw std::runtime_error(
            "Request in running queue must exists in Request map");
    }

    ScheduledRequest scheduled_request = ScheduledRequest{
        .request_id = request.request_id,
        .num_scheduled_tokens = num_scheduled_tokens,
        .block_ids = std::vector<kv_cache::BlockID>(block_ids.value().begin(),
                                                    block_ids.value().end())};
    return scheduled_request;
}

SchedulerOutput Scheduler::schedule() {
    // core logic of scheduler

    size_t remaining_token_budget = _spec.max_num_batch_tokens;
    SchedulerOutput scheduler_output =
        SchedulerOutput{.total_scheduled_tokens = 0};
    bool did_preempt = false;

    size_t index = 0;

    // schedule running requests first
    while (index < _running.size() && remaining_token_budget > 0) {
        // treat decode, prefill request as same
        // schedule target tokens
        // decode: token_ids.size() - computed_tokens = 1
        // chunked prefill: token_ids.size() - computed_tokens > 1
        // limited by chunked prefill maximum tokens, and token budget

        Request &request = _running.at(index);
        size_t num_scheduled_tokens = std::min(
            {request.token_ids.size() - request.num_computed_tokens,
             remaining_token_budget, _spec.max_chunked_prefill_tokens});

        if (num_scheduled_tokens == 0) {
            // usually won't happen, unless max_chunked_prefill_tokens=0
            index += 1;
            continue;
        }

        size_t num_target_tokens =
            request.num_computed_tokens + num_scheduled_tokens;

        RequestID current_request_id = request.request_id;
        bool preempt_itself = false;
        // kv cache manager allocate blocks
        while (!_kv_cache_manager.reserve(request, num_target_tokens)) {
            // reserve unsuccessful, no free blocks available
            // preempt requests, FCFS pop from last
            Request &preempted_request = _running.back();

            _kv_cache_manager.free_request(preempted_request);
            preempted_request.num_computed_tokens = 0;
            RequestID preempted_request_id = preempted_request.request_id;

            // pop from running queue and add to waiting
            // std::move avoid copying
            _waiting.push_front(std::move(preempted_request));
            _running.pop_back();
            did_preempt = true;

            if (preempted_request_id == current_request_id) {
                // request preempted itself
                // stop scheduling running requests
                preempt_itself = true;
                break;
            }
        }

        if (preempt_itself) {
            break;
        }

        // reserve successful
        // add to schedule output
        remaining_token_budget -= num_scheduled_tokens;

        ScheduledRequest scheduled_request =
            create_scheduled_request(request, num_scheduled_tokens);

        // add to scheduler output
        scheduler_output.scheduled_requests.push_back(
            std::move(scheduled_request));
        scheduler_output.total_scheduled_tokens += num_scheduled_tokens;

        index += 1;
    }

    // schedule waiting requests
    // only when remaining token budget > 0
    // running queue length < max_num_running_reqs
    while (!did_preempt && !_waiting.empty() &&
           _running.size() < _spec.max_num_running_reqs &&
           remaining_token_budget > 0) {
        Request &new_request = _waiting.front();
        // comparing block hashes, no gpu workload

        new_request.num_computed_tokens =
            _kv_cache_manager.reuse_cached_blocks(new_request);

        // try reserve
        size_t num_scheduled_tokens = std::min(
            {new_request.token_ids.size() - new_request.num_computed_tokens,
             remaining_token_budget, _spec.max_chunked_prefill_tokens});
        size_t num_target_tokens =
            num_scheduled_tokens + new_request.num_computed_tokens;
        if (_kv_cache_manager.reserve(new_request, num_target_tokens)) {
            // reserve successful
            // add to running queue
            ScheduledRequest scheduled_request =
                create_scheduled_request(new_request, num_scheduled_tokens);

            // add to scheduler output
            scheduler_output.scheduled_requests.push_back(
                std::move(scheduled_request));
            scheduler_output.total_scheduled_tokens += num_scheduled_tokens;
            remaining_token_budget -= num_scheduled_tokens;

            _running.push_back(std::move(new_request));
            _waiting.pop_front();
        } else {
            // no available kv blocks, release request
            _kv_cache_manager.free_request(new_request);
            new_request.num_computed_tokens = 0;
            break;
        }
    }

    return scheduler_output;
}

} // namespace scheduler
