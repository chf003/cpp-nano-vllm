#pragma once

#include "compute/backend_spec.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "model/model_spec.hpp"
#include "scheduler/scheduler_spec.hpp"
#include <cstddef>
#include <string>

namespace YAML {
class Node;
}

namespace engine {

struct EngineSpec {
    // memory related
    // (workspace - model weight - allocated by others) * kv_cache_utilization
    float kv_cache_memory_utilization = 0.8;
    std::string tokenizer_path = "";

    // Maximum generated tokens per request, shared by all requests.
    size_t global_max_new_tokens = 256;

    kv_cache::KVCacheSpec kv_cache_spec;
    compute::BackendSpec backend_spec;
    model::ModelSpec model_spec;
    scheduler::SchedulerSpec scheduler_spec;

    static EngineSpec from_yaml(const YAML::Node &node);
    void validate() {

        if (!(kv_cache_memory_utilization > 0.0f &&
              kv_cache_memory_utilization <= 1.0f)) {
            throw std::invalid_argument(
                "kv_cache_memory_utilization must be in (0, 1]");
        }
        if (global_max_new_tokens == 0) {
            throw std::invalid_argument("global_max_new_tokens must be positive");
        }

        // validate child specs
        kv_cache_spec.validate();
        backend_spec.validate();
        model_spec.validate();
        scheduler_spec.validate();
    }
};

} // namespace engine
