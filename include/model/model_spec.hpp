#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace YAML {
class Node;
}

namespace model {
struct ModelSpec {

    std::string model_name = "dummy";
    // TODO: replace, speculate weight bytes with model name
    size_t model_max_seq_len = 128000;
    size_t model_weight_bytes = size_t{1} * 1024 * 1024 * 1024;

    static ModelSpec from_yaml(const YAML::Node &node);
    void validate() {
        // TODO use supported list
        if (model_name != "dummy") {
            throw std::invalid_argument("model not supported");
        }
        if (model_max_seq_len == 0) {
            throw std::invalid_argument("model must have context window >0");
        }
        if (model_weight_bytes == 0) {
            throw std::invalid_argument("model must have weight size >0");
        }
    }
};
} // namespace model
