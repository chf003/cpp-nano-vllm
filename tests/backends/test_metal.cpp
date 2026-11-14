#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "gtest/gtest.h"
#include <Security/cssmconfig.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

// Test Buffer
TEST(MetalBufferTest, Data) {
    auto backend = compute::MetalBackend(std::filesystem::path{METALLIB_PATH});

    // float32 buffer
    auto buffer_f32 = backend.allocate(compute::DType::Float32, 3);

    const std::vector<float> vec_f32 = std::vector<float>{1.1, 16.2, 256.3};
    buffer_f32->upload(std::as_bytes(std::span{vec_f32}));
    // confirm buffer byte match
    auto buffer_f32_data =
        compute::MetalBuffer::as_metalbuffer(*buffer_f32.get())
            .data()
            ->contents();
    auto buffer_f32_data_cast = static_cast<float *>(buffer_f32_data);
    EXPECT_EQ(buffer_f32_data_cast[0], vec_f32[0]);
    EXPECT_EQ(buffer_f32_data_cast[1], vec_f32[1]);
    EXPECT_EQ(buffer_f32_data_cast[2], vec_f32[2]);

    // uint8 buffer
    auto buffer_uint8 = backend.allocate(compute::DType::Uint8, 3);

    const std::vector<uint8_t> vec_uint8 =
        std::vector<uint8_t>{1, 16, std::numeric_limits<uint8_t>::max()};
    buffer_uint8->upload(std::as_bytes(std::span{vec_uint8}));
    auto buffer_uint8_data =
        compute::MetalBuffer::as_metalbuffer(*buffer_uint8.get())
            .data()
            ->contents();
    auto buffer_uint8_data_cast = static_cast<uint8_t *>(buffer_uint8_data);
    EXPECT_EQ(buffer_uint8_data_cast[0], vec_uint8[0]);
    EXPECT_EQ(buffer_uint8_data_cast[1], vec_uint8[1]);
    EXPECT_EQ(buffer_uint8_data_cast[2], vec_uint8[2]);
    // overflow
    buffer_uint8_data_cast[2] += 1;
    EXPECT_EQ(buffer_uint8_data_cast[2], 0);
}

// Test Backend
