#pragma once

#include "compute/backend.hpp"
#include "model/model_output.hpp"
#include "scheduler/scheduler.hpp"
namespace model {
class ModelRunner {
  public:
    // ModelRunner(compute::Backend)
    ModelOutput execute(const scheduler::SchedulerOutput &scheduler_output);
};
} // namespace model
