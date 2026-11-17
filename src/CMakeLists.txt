add_library(tensor_lib STATIC
    tensor.cpp
)
target_compile_features(tensor_lib PUBLIC cxx_std_20)
target_include_directories(tensor_lib PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(tensor_lib PUBLIC
    backend
)
