# Build the test executable.
add_executable(test_add test_add.cpp)
add_test(NAME add_basic COMMAND test_add)
target_include_directories(test_add PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

add_executable(test_backend backends/test_cpu_backend.cpp
    backends/test_dtype.cpp backends/test_metal.cpp)

target_include_directories(test_backend PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)
# link library
target_link_libraries(test_backend PRIVATE
    GTest::gtest_main backend)
target_compile_definitions(test_backend PRIVATE
        METALLIB_PATH="${METALLIB_PATH}"
    )

add_executable(test_tensor tensor/test_tensor.cpp)

target_include_directories(test_tensor PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
    )
# link library
target_link_libraries(test_tensor PRIVATE
        GTest::gtest_main backend)
target_compile_definitions(test_tensor PRIVATE
            METALLIB_PATH="${METALLIB_PATH}"
        )


add_executable(test_kv kv_cache/test_kvcache.cpp kv_cache/test_kvblock.cpp)

target_include_directories(test_kv PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
    )
# link library
target_link_libraries(test_kv PRIVATE
        GTest::gtest_main backend kv_cache_lib)
target_compile_definitions(test_kv PRIVATE
            METALLIB_PATH="${METALLIB_PATH}"
        )

add_executable(test_scheduler scheduler/test_scheduler.cpp)
target_link_libraries(test_scheduler PRIVATE
    GTest::gtest_main scheduler_lib cpu_backend)
target_compile_options(test_scheduler PRIVATE -fno-access-control)

add_executable(test_sampler models/sampler.cpp)
target_link_libraries(test_sampler PRIVATE
    GTest::gtest_main model_runner_lib)
target_compile_definitions(test_sampler PRIVATE
    METALLIB_PATH="${METALLIB_PATH}")

add_executable(test_layers models/layers.cpp)
target_link_libraries(test_layers PRIVATE
    GTest::gtest_main model_runner_lib)
target_compile_definitions(test_layers PRIVATE
    METALLIB_PATH="${METALLIB_PATH}")

add_executable(test_qwen3 models/qwen3.cpp)
target_link_libraries(test_qwen3 PRIVATE
    GTest::gtest_main model_runner_lib)
target_compile_definitions(test_qwen3 PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
    QWEN3_TOKENIZER_PATH="${PROJECT_SOURCE_DIR}/.cache/weights/qwen3-0.6b/tokenizer.json")


add_executable(test_yaml engine/test_yaml.cpp)
target_include_directories(test_yaml PRIVATE
                "${PROJECT_SOURCE_DIR}/include"
            )
# link library
target_link_libraries(test_yaml PRIVATE
                GTest::gtest_main yaml_utils)
target_compile_definitions(test_yaml PRIVATE
    TEST_CONFIG_PATH="${CMAKE_CURRENT_BINARY_DIR}/configs/config_base.yaml")

# copy config file to build directory
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/configs/config_base.yaml"
"${CMAKE_CURRENT_BINARY_DIR}/configs/config_base.yaml" COPYONLY)




include(GoogleTest)
gtest_discover_tests(test_backend)
gtest_discover_tests(test_tensor)
gtest_discover_tests(test_kv)
gtest_discover_tests(test_scheduler)
gtest_discover_tests(test_sampler)
gtest_discover_tests(test_layers)
gtest_discover_tests(test_qwen3)
gtest_discover_tests(test_yaml)
