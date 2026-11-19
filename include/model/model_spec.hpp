#pragma once

#include <cstddef>

namespace YAML {
class Node;
}

namespace models {
struct ModelSpec {
    // TODO: replace, speculate weight bytes with model name
    size_t model_weight_bytes = size_t{1} * 1024 * 1024 * 1024;

    static ModelSpec from_yaml(const YAML::Node &node);
};
} // namespace models
