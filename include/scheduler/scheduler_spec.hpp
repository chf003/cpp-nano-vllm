#pragma once

#include <cstddef>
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

    static SchedulerSpec from_yaml(const YAML::Node &node);
};

} // namespace scheduler
