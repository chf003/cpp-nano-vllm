#pragma once

#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler_spec.hpp"
#include <cstddef>
#include <vector>

namespace model {
struct ModelOutput;
}

namespace scheduler {

struct ScheduledRequest {
    RequestID request_id;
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
                                  const SchedulerOutput scheduler_output);
    void finish_request(RequestID request_id);

  private:
    kv_cache::KVCacheManager &_kv_cache_manager;
    SchedulerSpec _spec;
    std::deque<Request> _running;
    std::deque<Request> _waiting;

    ScheduledRequest
    create_scheduled_request(const Request &request,
                             size_t num_scheduled_tokens) const;
};

} // namespace scheduler
