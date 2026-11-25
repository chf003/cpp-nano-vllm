#pragma once

#include <cstddef>
#include <string>

namespace YAML {
class Node;
}

namespace model {
struct ModelSpec {

    std::string model_name = "dummy";
    // TODO: replace, speculate weight bytes with model name
    size_t model_weight_bytes = size_t{1} * 1024 * 1024 * 1024;

    static ModelSpec from_yaml(const YAML::Node &node);
};
} // namespace model
