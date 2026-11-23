#pragma once

#include "compute/backend_spec.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "model/model_spec.hpp"
#include "scheduler/scheduler_spec.hpp"
#include <cstddef>

namespace YAML {
class Node;
}

namespace engine {

struct EngineSpec {
    // memory related
    // (workspace - model weight - allocated by others) * kv_cache_utilization
    float kv_cache_memory_utilization = 0.8;
    kv_cache::KVCacheSpec kv_cache_spec;
    compute::BackendSpec backend_spec;
    models::ModelSpec model_spec;
    scheduler::SchedulerSpec scheduler_spec;

    static EngineSpec from_yaml(const YAML::Node &node);
};

} // namespace engine
