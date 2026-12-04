#pragma once

#include <Metal/MTLComputePipeline.hpp>
#include <Metal/Metal.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace kernels {

// using KernelPipelines =
//     std::unordered_map<std::string, MTL::ComputePipelineState &>;
//
// inline MTL::ComputePipelineState &
// get_pipeline(const std::string &name, const KernelPipelines &pipelines) {
//     auto it = pipelines.find(name);
//     if (it == pipelines.end()) {
//         throw std::runtime_error("pipeline not found");
//     }
//     return it->second;
// }
//

// implement a op planner, which select op dynamically at compile time
// Imagination:
// 1. planner decide which op to use for an operation. for example
//    use cholesky or conjugate gradient for solving linear systems
// 2. fetch the selected op's pipeline, for example
//    CholeskyPipelines->load_from_library(library);
//    TODO: pipelines should implement an interface KernelPipelines;
//          with a load_from_library visual method
// 3. call op.
//    TODO: perhaps use interface, for example BaseOP, LinearSystemOP,
//    To decide which op options to select from.

} // namespace kernels
