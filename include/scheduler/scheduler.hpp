#pragma once

#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache.hpp"
#include "model/model_output.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler_spec.hpp"
#include <cstddef>
#include <deque>
#include <memory>
#include <vector>

namespace scheduler {

struct ScheduledRequest {
    std::shared_ptr<Request> request;
    size_t num_scheduled_tokens;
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
    void update_from_model_output(const model::ModelOutput &model_output,
                                  SchedulerOutput &scheduler_output);

  private:
    kv_cache::KVCacheManager &_kv_cache_manager;
    SchedulerSpec _spec;
    std::deque<std::shared_ptr<Request>> _running;
    std::deque<std::shared_ptr<Request>> _waiting;

    ScheduledRequest
    create_scheduled_request(const std::shared_ptr<Request> &request,
                             size_t num_scheduled_tokens) const;
    bool is_request_finished(const Request &request) const;
    void cleanup_reqests();
    void finish_request(Request &request);
};

} // namespace scheduler
