#pragma once
#include "compute/backend.hpp"
#include "model/model_spec.hpp"
#include "model/model_types.hpp"

namespace model {

class DummyModel : public ModelInterface {
  public:
    DummyModel(ModelSpec spec, compute::Backend &backend);
    ModelOutput forward(const ModelInput &model_input,
                        compute::Session &session,
                        kv_cache::KVCacheStorage &kv_cache_storage) override;
};

} // namespace model
