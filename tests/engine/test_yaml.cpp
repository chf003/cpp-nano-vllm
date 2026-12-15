#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "engine/engine_spec.hpp"
#include <cstddef>
#include <gtest/gtest.h>
#include <string>
#include <yaml-cpp/yaml.h>

TEST(Config, LoadYamlConfig) {
    const auto root = YAML::LoadFile(TEST_CONFIG_PATH);
    const auto config = root["engine"];
    const auto spec = engine::EngineSpec::from_yaml(config);

    EXPECT_FLOAT_EQ(spec.kv_cache_memory_utilization,
                    config["kv_cache_memory_utilization"].as<float>());

    const auto kv_cache = config["kv_cache"];
    // now derived from model spec during initialization
    // EXPECT_EQ(spec.kv_cache_spec.num_layers,
    //           kv_cache["num_layers"].as<size_t>());
    // EXPECT_EQ(spec.kv_cache_spec.tokens_per_block,
    //           kv_cache["tokens_per_block"].as<size_t>());
    // EXPECT_EQ(spec.kv_cache_spec.num_kv_heads,
    //           kv_cache["num_kv_heads"].as<size_t>());
    // EXPECT_EQ(spec.kv_cache_spec.head_dim,
    // kv_cache["head_dim"].as<size_t>());
    EXPECT_STRCASEEQ(compute::dtype_name(spec.kv_cache_spec.dtype).data(),
                     kv_cache["dtype"].as<std::string>().c_str());

    const auto backend = config["backend"];
    EXPECT_STRCASEEQ(compute::backend_name(spec.backend_spec.kind).data(),
                     backend["kind"].as<std::string>().c_str());
    EXPECT_EQ(spec.backend_spec.recommended_working_size_bytes,
              backend["recommended_working_size_bytes"].as<size_t>());
    EXPECT_EQ(spec.backend_spec.max_buffer_bytes,
              backend["max_buffer_bytes"].as<size_t>());

    EXPECT_EQ(spec.model_spec.model_weight_bytes,
              config["model"]["model_weight_bytes"].as<size_t>());
}
