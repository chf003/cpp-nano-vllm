#include "compute/backend.hpp"
#include "compute/backend_spec.hpp"
#include "compute/dtype.hpp"
#include "engine/engine_spec.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "model/model_spec.hpp"
#include "scheduler/scheduler_spec.hpp"
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <yaml-cpp/yaml.h>

namespace {

size_t positive_size(const YAML::Node &node, const char *key) {
    const auto field = node[key];
    if (!field) {
        throw std::invalid_argument(std::string("Missing required field: ") +
                                    key);
    }

    const auto value = field.as<size_t>();
    if (value == 0) {
        throw std::invalid_argument(std::string(key) + " must be positive");
    }
    return value;
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return s;
}

} // namespace

namespace engine {
EngineSpec EngineSpec::from_yaml(const YAML::Node &node) {
    // suppose caller pass in root["engine"]
    if (!node.IsMap()) {
        throw std::invalid_argument("EngineSpec must be a YAML mapping");
    }
    EngineSpec spec;
    // Optional field with default
    spec.kv_cache_memory_utilization =
        node["kv_cache_memory_utilization"].as<float>(0.8f);
    if (node["tokenizer_path"]) {
        spec.tokenizer_path = node["tokenizer_path"].as<std::string>();
    }
    if (node["global_max_new_tokens"]) {
        spec.global_max_new_tokens = positive_size(node, "global_max_new_tokens");
    }

    // Required nested sections
    if (!node["kv_cache"] || !node["backend"] || !node["model"]) {
        throw std::invalid_argument(
            "Missing required engine configuration section");
    }

    spec.kv_cache_spec = kv_cache::KVCacheSpec::from_yaml(node["kv_cache"]);
    spec.backend_spec = compute::BackendSpec::from_yaml(node["backend"]);
    spec.model_spec = model::ModelSpec::from_yaml(node["model"]);
    // optional config
    spec.scheduler_spec =
        node["scheduler"]
            ? scheduler::SchedulerSpec::from_yaml(node["scheduler"])
            : scheduler::SchedulerSpec{};

    return spec;
}

} // namespace engine

namespace compute {
BackendSpec BackendSpec::from_yaml(const YAML::Node &node) {
    if (!node.IsMap()) {
        throw std::invalid_argument("BackendSpec must be a YAML mapping");
    }

    BackendSpec spec{};
    if (node["kind"]) {
        const auto kind = node["kind"].as<std::string>();
        spec.kind = backend_kind_from_string(to_lower(kind));
    }

    if (node["recommended_working_size_bytes"]) {
        spec.recommended_working_size_bytes =
            positive_size(node, "recommended_working_size_bytes");
    }
    if (node["max_buffer_bytes"]) {
        spec.max_buffer_bytes = positive_size(node, "max_buffer_bytes");
    }

    const auto path = node["metallib_path"];
    if (path && !path.IsNull()) {
        spec.metallib_path = std::filesystem::path{path.as<std::string>()};
    }

    return spec;
}
} // namespace compute

namespace kv_cache {

KVCacheSpec KVCacheSpec::from_yaml(const YAML::Node &node) {
    if (!node.IsMap()) {
        throw std::invalid_argument("KVCacheSpec must be a YAML mapping");
    }

    KVCacheSpec spec{};
    spec.tokens_per_block = positive_size(node, "tokens_per_block");

    const auto dtype = node["dtype"].as<std::string>();

    spec.dtype = compute::dtype_from_string(to_lower(dtype));

    return spec;
}

} // namespace kv_cache

namespace model {

ModelSpec ModelSpec::from_yaml(const YAML::Node &node) {
    if (!node.IsMap()) {
        throw std::invalid_argument("ModelSpec must be a YAML mapping");
    }

    ModelSpec spec{};
    if (node["model_name"]) {
        spec.model_name = to_lower(node["model_name"].as<std::string>());
    }
    if (node["sampler"]) {
        spec.sampler = to_lower(node["sampler"].as<std::string>());
    }
    if (node["model_weight_path"]) {
        spec.model_weight_path = node["model_weight_path"].as<std::string>();
    }

    spec.load_model_config();
    return spec;
}

} // namespace model

namespace scheduler {
SchedulerSpec SchedulerSpec::from_yaml(const YAML::Node &node) {
    if (!node.IsMap()) {
        throw std::invalid_argument("SchedulerSpec must be a YAML mapping");
    }

    SchedulerSpec spec{};
    if (node["max_num_batch_tokens"]) {
        spec.max_num_batch_tokens = positive_size(node, "max_num_batch_tokens");
    }
    if (node["max_num_running_reqs"]) {
        spec.max_num_running_reqs = positive_size(node, "max_num_running_reqs");
    }
    if (node["max_chunked_prefill_tokens"]) {
        spec.max_chunked_prefill_tokens =
            positive_size(node, "max_chunked_prefill_tokens");
    }
    return spec;
}
} // namespace scheduler
