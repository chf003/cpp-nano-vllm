#include "scheduler/scheduler.hpp"
#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache.hpp"
#include "model/model_types.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler_spec.hpp"
#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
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
        request.num_prompt_tokens >= _spec.max_seq_len ||
        request.num_prompt_tokens == 0 ||
        request.num_prompt_tokens != request.token_ids.size() ||
        request.generation_config.max_new_tokens == 0) {
        return false;
    }

    request.status = RequestStatus::WAITING;
    request.num_computed_tokens = 0;
    auto [it, inserted] =
        _requests.try_emplace(request.request_id, std::move(request));

    if (!inserted) {
        throw std::runtime_error("RequestID already exists");
    }

    try {
        _waiting.push_back(it->second.request_id);
    } catch (...) {
        _requests.erase(it);
        throw;
    }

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

    auto scheduled_token_start =
        request.token_ids.begin() + request.num_computed_tokens;
    ScheduledRequest scheduled_request = ScheduledRequest{
        .request_id = request.request_id,
        .scheduled_token_ids = std::vector<kv_cache::TokenID>(
            scheduled_token_start,
            scheduled_token_start + num_scheduled_tokens),
        .scheduled_start_position = request.num_computed_tokens,
        .block_ids = std::vector<kv_cache::BlockID>(block_ids.value().begin(),
                                                    block_ids.value().end())};
    return scheduled_request;
}

std::optional<FinishReason>
Scheduler::check_finish_reason(const Request &request) const {
    if (_spec.eos_token_id &&
        request.token_ids.size() > request.num_prompt_tokens &&
        request.token_ids.back() == *_spec.eos_token_id) {
        return FinishReason::EOS;
    }
    const size_t num_generated_tokens =
        request.token_ids.size() - request.num_prompt_tokens;
    const size_t max_new_tokens = std::min(
        request.generation_config.max_new_tokens.value_or(_spec.max_new_tokens),
        _spec.max_new_tokens);
    if (num_generated_tokens >= max_new_tokens ||
        request.token_ids.size() >= _kv_cache_manager.max_cache_tokens() ||
        request.token_ids.size() >= _spec.max_seq_len) {
        return FinishReason::LENGTH;
    }
    return std::nullopt;
}

FinishedRequest Scheduler::finish_request(Request &request,
                                          FinishReason reason) {
    // Keep the full token sequence intact until cache_computed_blocks runs.
    std::vector<kv_cache::TokenID> generated(request.token_ids.begin() +
                                                 request.num_prompt_tokens,
                                             request.token_ids.end());
    request.status = RequestStatus::FINISHED;
    return FinishedRequest{.request_id = request.request_id,
                           .generated_token_ids = std::move(generated),
                           .finish_reason = reason};
}

void Scheduler::cleanup_requests() {
    // clean up terminated and finished requests in running, waiting queue
    size_t index = 0;
    while (index < _running.size()) {
        Request &request = get_request_by_id(_running.at(index));
        if (request.status == RequestStatus::FINISHED ||
            request.status == RequestStatus::TERMINATED) {
            // free blocks, remove from queue
            _kv_cache_manager.free_request(request);
            _running.erase(_running.begin() + index);
            _requests.erase(request.request_id);
        } else {
            index += 1;
        }
    }

    index = 0;
    while (index < _waiting.size()) {
        Request &request = get_request_by_id(_waiting.at(index));
        if (request.status == RequestStatus::FINISHED ||
            request.status == RequestStatus::TERMINATED) {
            // free blocks, remove from queue
            _kv_cache_manager.free_request(request);
            _waiting.erase(_waiting.begin() + index);
            _requests.erase(request.request_id);
        } else {
            index += 1;
        }
    }
}

SchedulerOutput Scheduler::schedule() {
    // core logic of scheduler

    // ensure terminated and finished request cleanup
    cleanup_requests();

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

        Request &request = get_request_by_id(_running.at(index));
        if (request.status != RequestStatus::RUNNING) {
            throw std::runtime_error(
                "Active requests in running queue must have status running");
        }

        size_t num_scheduled_tokens =
            std::min({request.token_ids.size() - request.num_computed_tokens,
                      remaining_token_budget, _spec.max_chunked_prefill_tokens,
                      _spec.max_seq_len - request.num_computed_tokens});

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
            Request &preempted_request = get_request_by_id(_running.back());

            _kv_cache_manager.free_request(preempted_request);
            preempted_request.num_computed_tokens = 0;
            RequestID preempted_request_id = preempted_request.request_id;

            // pop from running queue and add to waiting
            // std::move avoid copying
            preempted_request.status = RequestStatus::WAITING;
            _waiting.push_front(_running.back());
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
        Request &new_request = get_request_by_id(_waiting.front());
        // comparing block hashes, no gpu workload
        if (new_request.status != RequestStatus::WAITING) {
            throw std::runtime_error(
                "Active requests in waiting queue must have status waiting");
        }

        new_request.num_computed_tokens =
            _kv_cache_manager.reuse_cached_blocks(new_request);

        // try reserve
        size_t num_scheduled_tokens = std::min(
            {new_request.token_ids.size() - new_request.num_computed_tokens,
             remaining_token_budget, _spec.max_chunked_prefill_tokens,
             _spec.max_seq_len - new_request.num_computed_tokens});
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

            new_request.status = RequestStatus::RUNNING;
            _running.push_back(_waiting.front());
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

std::vector<FinishedRequest>
Scheduler::update_from_model_output(const model::SamplerOutput &sample_output,
                                    const SchedulerOutput &scheduler_output) {
    // suppose 1 sampled token per request
    if (scheduler_output.scheduled_requests.size() !=
        sample_output.sampled_tokens.size()) {
        throw std::runtime_error(
            "Sampled tokens size not match scheduled target tokens");
    }

    size_t index = 0;
    std::vector<FinishedRequest> finished_requests;
    while (index < scheduler_output.scheduled_requests.size()) {
        const ScheduledRequest &scheduled_request =
            scheduler_output.scheduled_requests.at(index);
        Request &request = get_request_by_id(scheduled_request.request_id);
        // update num computed tokens
        request.num_computed_tokens +=
            scheduled_request.scheduled_token_ids.size();

        if (request.num_computed_tokens == request.token_ids.size()) {
            // update tokens for decode request
            // suppose only 1 sampled tokens for each request
            kv_cache::TokenID token_id = sample_output.sampled_tokens[index];
            request.token_ids.push_back(token_id);

            // check if request finished
            // if finished, release request, status -> finished
            if (auto reason = check_finish_reason(request)) {
                // remove from queue and cache later
                finished_requests.push_back(finish_request(request, *reason));
            }
        }

        // cache new computed tokens
        // physical kv caches already written
        // virtual kv block requires hash update
        _kv_cache_manager.cache_computed_blocks(request);

        index += 1;
    }

    cleanup_requests();
    return finished_requests;
}

} // namespace scheduler
