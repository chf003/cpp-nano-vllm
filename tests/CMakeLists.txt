# Build the test executable.
add_executable(test_add test_add.cpp)

# Let #include "add.hpp" find the header under include/.
target_include_directories(test_add PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

# Register the executable with CTest.
add_test(NAME add_basic COMMAND test_add)
