cmake_minimum_required(VERSION 3.16)

# --- Project ---
project(cpp-nano-vllm VERSION 1.0.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- External Dependencies ---
include(FetchContent)
FetchContent_Declare(
    metal_cpp
    GIT_REPOSITORY https://github.com/apple/metal-cpp.git
    GIT_TAG release/metal-cpp_macOS27_iOS27
)
FetchContent_MakeAvailable(metal_cpp)

# --- Metal C++ Runtime Library ---
add_library(metal_cpp_runtime STATIC
    backends/metal/metal_cpp.cpp
)
target_include_directories(metal_cpp_runtime SYSTEM PUBLIC
    "${metal_cpp_SOURCE_DIR}"
)
target_compile_features(metal_cpp_runtime PUBLIC cxx_std_20)
target_link_libraries(metal_cpp_runtime PUBLIC
    "-framework Foundation"
    "-framework Metal"
)

# --- Add Subdirectories ---
add_subdirectory(backends/metal/kernels)


# --- Hello World Executable ---
add_executable(hello_world src/hello_world.cpp)
target_compile_features(hello_world PRIVATE cxx_std_20)
target_link_libraries(hello_world PRIVATE metal_cpp_runtime)

# --- Hello Metal Executable ---
add_executable(hello_metal src/hello_metal.cpp)
target_compile_features(hello_metal PRIVATE cxx_std_20)
target_link_libraries(hello_metal PRIVATE metal_cpp_runtime)
# link the metallib path to the hello_world target
add_dependencies(hello_metal metal_kernels)
target_compile_definitions(hello_metal PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
)


# --- add unit tests ---
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
