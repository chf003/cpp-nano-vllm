cmake_minimum_required(VERSION 3.16)

# --- Project ---
project(cpp-nano-vllm VERSION 1.0.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- External Dependencies ---
include(FetchContent)

# --- yaml-cpp ---
FetchContent_Declare(
  yaml-cpp
  GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
  GIT_TAG yaml-cpp-0.9.0
)
FetchContent_MakeAvailable(yaml-cpp)

# --- json ---
FetchContent_Declare(
  nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.12.0
)
FetchContent_MakeAvailable(nlohmann_json)



# --- Add Subdirectories ---
add_subdirectory(backends/metal/kernels)
add_subdirectory(src/)
add_subdirectory(backends/)
add_subdirectory(examples/)

add_executable(benchmark src/benchmark.cpp)
target_compile_features(benchmark PRIVATE cxx_std_20)
target_include_directories(benchmark PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(benchmark PRIVATE cpu_backend metal_backend)
target_compile_definitions(benchmark PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
)

# --- add unit tests ---
# use google test framework
include(CTest)
if(BUILD_TESTING)
    # import gtest
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.17.0
    )
    FetchContent_MakeAvailable(googletest)

    add_subdirectory(tests)
endif()
