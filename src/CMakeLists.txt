add_library(tensor_lib STATIC
    tensor.cpp
)
target_compile_features(tensor_lib PUBLIC cxx_std_20)
target_include_directories(tensor_lib PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)

add_library(kv_cache_lib STATIC
    kv_cache.cpp
)
target_compile_features(kv_cache_lib PUBLIC cxx_std_20)
target_include_directories(kv_cache_lib PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(kv_cache_lib PUBLIC tensor_lib)


add_library(scheduler_lib STATIC
    scheduler.cpp
)
target_compile_features(scheduler_lib PUBLIC cxx_std_20)
target_include_directories(scheduler_lib PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(scheduler_lib PUBLIC kv_cache_lib)


add_library(model_runner_lib STATIC
    model_runner.cpp
    model_impls/dummy_model.cpp
    model_impls/qwen3.cpp
    model_impls/layers.cpp
    model_impls/sampler.cpp
    safe_tensor.cpp
    tokenizer.cpp
)
target_compile_features(model_runner_lib PUBLIC cxx_std_20)
target_include_directories(model_runner_lib PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/backends/metal/kernels/headers"
)
target_link_libraries(model_runner_lib PUBLIC
    kv_cache_lib
    scheduler_lib
    backend
    nlohmann_json::nlohmann_json
    hf_tokenizer
)


add_library(yaml_utils STATIC yaml.cpp)
target_compile_features(yaml_utils PUBLIC cxx_std_20)
target_include_directories(yaml_utils PUBLIC
        "${PROJECT_SOURCE_DIR}/include"
    )
target_link_libraries(yaml_utils PUBLIC yaml-cpp::yaml-cpp)


add_library(engine STATIC engine.cpp)
target_compile_features(engine PUBLIC cxx_std_20)
target_include_directories(engine PUBLIC
        "${PROJECT_SOURCE_DIR}/include"
    )
target_link_libraries(engine PUBLIC yaml_utils model_runner_lib)

add_executable(server server.cpp)
target_link_libraries(server PRIVATE engine httplib::httplib)
