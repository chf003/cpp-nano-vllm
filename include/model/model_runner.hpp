#pragma once

#include "compute/backend.hpp"
#include "kv_cache/kv_cache.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "model/model_spec.hpp"
#include "model/model_types.hpp"
#include "scheduler/scheduler.hpp"
#include <algorithm>
#include <cstddef>
#include <memory>

namespace model {

std::unique_ptr<ModelInterface> create_model(const model::ModelSpec &model_spec,
                                             compute::Backend &backend);

std::unique_ptr<Sampler> create_sampler(const model::ModelSpec &model_spec,
                                        compute::Backend &backend);

class ModelRunner {
  public:
    ModelRunner(compute::Backend &backend,
                kv_cache::KVCacheStorage &kv_cache_manager,
                model::ModelSpec model_spec);
    ModelOutput execute(const scheduler::SchedulerOutput &scheduler_output);
    SamplerOutput sample(ModelOutput &model_output);

  private:
    kv_cache::KVCacheStorage &_kv_cache_storage;
    compute::Backend &_backend;
    model::ModelSpec _model_spec;
    std::unique_ptr<model::ModelInterface> _model;
    std::unique_ptr<model::Sampler> _sampler;

    ModelInput
    prepare_inputs(const scheduler::SchedulerOutput &scheduler_output);
    void validate_scheduler_output(
        const scheduler::SchedulerOutput &scheduler_output);
    size_t max_blocks_per_request() const { return _model_spec.max_blocks; }
};
} // namespace model
