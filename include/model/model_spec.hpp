#pragma once

#include "compute/dtype.hpp"
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>

namespace YAML {
class Node;
}

inline const std::set<std::string> SUPPORTED_MODELS = {"dummy",
                                                       "qwen/qwen3-0.6b"};
inline const std::set<std::string> SUPPORTED_SAMPLERS = {"top1"};

namespace model {
struct ModelSpec {

    std::string model_name = "dummy";
    std::string sampler = "top1";
    std::string model_weight_path = "";

    // parameters set by engine
    u32 tokens_per_block = 0;
    u32 max_blocks = 0;

    // speculate weight bytes with model name
    size_t model_max_seq_len = 0;
    size_t model_weight_bytes = 0;
    u32 vocab_size = 0;
    u32 embedding_dim = 0;
    u32 head_dim = 0;
    u32 hq = 0;
    u32 hkv = 0;
    u32 mlp_hidden_dim = 0;
    u32 num_layers = 0;
    f32 rope_theta = 0;

    static ModelSpec from_yaml(const YAML::Node &node);
    void validate() {
        if (!SUPPORTED_MODELS.contains(model_name)) {
            throw std::invalid_argument("Unsupported model");
        }
        if (!SUPPORTED_SAMPLERS.contains(sampler)) {
            throw std::invalid_argument("Unsupported sampler");
        }
        if (model_max_seq_len == 0 || model_weight_bytes == 0 ||
            tokens_per_block == 0 || max_blocks == 0) {
            throw std::invalid_argument("invalid model spec configs");
        }
    }

    // set model configs in place
    void load_model_config() {
        if (this->model_name == "qwen/qwen3-0.6b") {
            // 32k
            this->model_max_seq_len = 32768;
            // ~2.3GB
            // TODO: add dtype
            this->model_weight_bytes = 2384199680;
            this->vocab_size = 151936;
            this->embedding_dim = 1024;
            this->head_dim = 128;
            this->hq = 16;
            this->hkv = 8;
            this->mlp_hidden_dim = 3072;
            this->num_layers = 28;
            this->rope_theta = 1000000;
        } else if (this->model_name == "dummy") {
            this->model_max_seq_len = 128000;
            this->model_weight_bytes = size_t{1} * 1024 * 1024 * 1024;
        } else {
            throw std::invalid_argument("Model not supported");
        }
    }
};

} // namespace model
