# Build the test executable.
add_executable(test_add test_add.cpp)
target_include_directories(test_add PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

add_executable(test_backend backends/test_cpu_backend.cpp
    backends/test_dtype.cpp)

target_include_directories(test_backend PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)
# link library
target_link_libraries(test_backend PRIVATE cpu_backend GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(test_backend)
