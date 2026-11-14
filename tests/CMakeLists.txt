# Build the test executable.
add_executable(test_add test_add.cpp)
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
    GTest::gtest_main cpu_backend metal_backend)
target_compile_definitions(test_backend PRIVATE
        METALLIB_PATH="${METALLIB_PATH}"
    )

include(GoogleTest)
gtest_discover_tests(test_backend)
