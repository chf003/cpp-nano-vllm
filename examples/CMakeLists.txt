# --- Hello World Executable ---
add_executable(hello_world hello_world.cpp)
target_compile_features(hello_world PRIVATE cxx_std_20)
target_link_libraries(hello_world PRIVATE metal_cpp_runtime)

# --- Hello Metal Executable ---
add_executable(hello_metal hello_metal.cpp)
target_compile_features(hello_metal PRIVATE cxx_std_20)
target_link_libraries(hello_metal PRIVATE metal_cpp_runtime)
# link the metallib path to the hello_world target
add_dependencies(hello_metal metal_kernels)
target_compile_definitions(hello_metal PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
)


add_executable(cholesky cholesky_benchmark.cpp)
target_compile_features(cholesky PRIVATE cxx_std_20)
target_link_libraries(cholesky PRIVATE metal_cpp_runtime
metal_kernel_ops backend)
# link the metallib path to the hello_world target
add_dependencies(cholesky metal_kernels)
target_compile_definitions(cholesky PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
)

add_executable(ols ols_benchmark.cpp)
target_compile_features(ols PRIVATE cxx_std_20)
target_link_libraries(ols PRIVATE metal_kernel_ops)
add_dependencies(ols metal_kernels)
target_compile_definitions(ols PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
)

add_executable(qwen3 qwen3.cpp)
target_compile_features(qwen3 PRIVATE cxx_std_20)
target_link_libraries(qwen3 PRIVATE model_runner_lib)
target_compile_definitions(qwen3 PRIVATE
    METALLIB_PATH="${METALLIB_PATH}"
)

add_executable(inference_benchmark inference_benchmark.cpp)
target_link_libraries(inference_benchmark PRIVATE model_runner_lib)
