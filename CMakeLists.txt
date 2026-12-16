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

# --- HTTP server ---
set(HTTPLIB_INSTALL OFF)
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF)
FetchContent_Declare(
  httplib
  GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
  GIT_TAG v0.70.0
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(httplib)

# add rust bindings
find_program(CARGO_EXECUTABLE NAMES cargo)
if(NOT CARGO_EXECUTABLE)
    message(FATAL_ERROR "Cargo is required for tokenizer_bridge")
endif()
set(TOKENIZER_CRATE_DIR "${PROJECT_SOURCE_DIR}/rust/tokenizer_bridge")
set(TOKENIZER_TARGET_DIR "${PROJECT_BINARY_DIR}/cargo")
set(TOKENIZER_ARCHIVE
    "${TOKENIZER_TARGET_DIR}/release/libtokenizer_bridge.a")
set(TOKENIZER_HEADERS "${TOKENIZER_TARGET_DIR}/cxxbridge")
# Imported include directories must exist during CMake configuration.
file(MAKE_DIRECTORY "${TOKENIZER_HEADERS}")
add_custom_target(tokenizer_bridge_build
    COMMAND "${CARGO_EXECUTABLE}" build
        --release
        --locked
        --manifest-path "${TOKENIZER_CRATE_DIR}/Cargo.toml"
        --target-dir "${TOKENIZER_TARGET_DIR}"
    BYPRODUCTS "${TOKENIZER_ARCHIVE}"
    WORKING_DIRECTORY "${TOKENIZER_CRATE_DIR}"
    COMMENT "Building Rust tokenizer bridge"
    VERBATIM
    USES_TERMINAL
)
add_library(hf_tokenizer STATIC IMPORTED GLOBAL)
set_target_properties(hf_tokenizer PROPERTIES
    IMPORTED_LOCATION "${TOKENIZER_ARCHIVE}"
    INTERFACE_INCLUDE_DIRECTORIES "${TOKENIZER_HEADERS}"
)
add_dependencies(hf_tokenizer tokenizer_bridge_build)
# Required by your current Rust static library on macOS.
target_link_libraries(hf_tokenizer INTERFACE iconv)


# --- Add Subdirectories ---
add_subdirectory(backends/metal/kernels)
add_subdirectory(src/)
add_subdirectory(backends/)
add_subdirectory(examples/)
add_subdirectory(validation EXCLUDE_FROM_ALL)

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
