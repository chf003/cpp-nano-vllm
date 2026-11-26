# --- cpp backend library ---
add_library(cpu_backend STATIC
    cpu/cpu_backend.cpp
    cpu/cpu_kernels.cpp
)
target_compile_features(cpu_backend PUBLIC cxx_std_20)
target_include_directories(cpu_backend PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(cpu_backend PUBLIC tensor_lib)


# --- Metal C++ Runtime Library ---
FetchContent_Declare(
    metal_cpp
    GIT_REPOSITORY https://github.com/apple/metal-cpp.git
    GIT_TAG release/metal-cpp_macOS27_iOS27
)
FetchContent_MakeAvailable(metal_cpp)

add_library(metal_cpp_runtime STATIC
    metal/metal_cpp.cpp
)
target_include_directories(metal_cpp_runtime SYSTEM PUBLIC
    "${metal_cpp_SOURCE_DIR}"
)

target_compile_features(metal_cpp_runtime PUBLIC cxx_std_20)
target_link_libraries(metal_cpp_runtime PUBLIC
    "-framework Foundation"
    "-framework Metal"
)


add_library(metal_backend STATIC
    metal/metal_backend.cpp
    metal/metal_kernels.cpp
)
target_compile_features(metal_backend PUBLIC cxx_std_20)
target_include_directories(metal_backend PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(metal_backend PUBLIC
    tensor_lib
    metal_cpp_runtime
)
target_compile_definitions(metal_backend PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
)

add_library(backend STATIC
    backend.cpp
)
target_compile_features(backend PUBLIC cxx_std_20)
target_include_directories(backend PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(backend PUBLIC
    cpu_backend metal_backend
)
target_compile_definitions(backend PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
)

# link dependency for metal_kernel_ops
target_link_libraries(metal_kernel_ops PUBLIC
    metal_cpp_runtime tensor_lib
)
target_link_libraries(metal_backend PRIVATE
    metal_kernel_ops
)
# ensure build order
add_dependencies(metal_backend metal_kernels)
