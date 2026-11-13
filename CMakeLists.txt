cmake_minimum_required(VERSION 3.16)

# --- Project ---
project(cpp-nano-vllm VERSION 1.0.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- External Dependencies ---
include(FetchContent)


# --- Add Subdirectories ---
add_subdirectory(backends/metal/kernels)
add_subdirectory(backends/)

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
