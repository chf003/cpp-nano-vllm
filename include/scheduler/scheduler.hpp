#pragma once

#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache.hpp"
#include "model/model_types.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler_spec.hpp"
#include <cstddef>
#include <deque>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace scheduler {

struct ScheduledRequest {
    RequestID request_id;

    std::vector<kv_cache::TokenID> scheduled_token_ids;
    size_t scheduled_start_position;
    std::vector<kv_cache::BlockID> block_ids;
};

struct SchedulerOutput {
    std::vector<ScheduledRequest> scheduled_requests;
    size_t total_scheduled_tokens;
};

class Scheduler {
  public:
    Scheduler(kv_cache::KVCacheManager &kv_cache_manager, SchedulerSpec spec);
    bool add_request(Request request);
    SchedulerOutput schedule();
    void update_from_model_output(const model::SamplerOutput &sample_output,
                                  const SchedulerOutput &scheduler_output);

  private:
    kv_cache::KVCacheManager &_kv_cache_manager;
    SchedulerSpec _spec;
    std::unordered_map<RequestID, Request> _requests;
    std::deque<RequestID> _running;
    std::deque<RequestID> _waiting;

    ScheduledRequest
    create_scheduled_request(const Request &request,
                             size_t num_scheduled_tokens) const;
    bool is_request_finished(const Request &request) const;
    Request &get_request_by_id(const RequestID request_id) {
        auto it = _requests.find(request_id);
        if (it == _requests.end()) {
            throw std::runtime_error("Request not exists");
        }
        return it->second;
    }
    bool is_request_exists(const RequestID request_id) const {
        return _requests.contains(request_id);
    }

    void cleanup_reqests();
    void finish_request(Request &request);
};

} // namespace scheduler
