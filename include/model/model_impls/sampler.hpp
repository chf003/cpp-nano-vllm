#pragma once
#include "compute/backend.hpp"
#include "model/model_runner.hpp"
#include "model/model_types.hpp"

namespace model {

class Top1Sampler : public Sampler {

    compute::Tensor sample(compute::Session &session,
                           ModelOutput &model_output) override;
};

} // namespace model
