#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "gtest/gtest.h"
#include <Security/cssmconfig.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

// Test Buffer
TEST(MetalBufferTest, Data) {
    auto backend = compute::MetalBackend(std::filesystem::path{METALLIB_PATH});

    // float32 buffer
    auto buffer_f32 = backend.allocate(3 * sizeof(float));
    EXPECT_EQ(buffer_f32->size_bytes(), 3 * sizeof(float));

    const std::vector<float> vec_f32 = std::vector<float>{1.1, 16.2, 256.3};
    buffer_f32->upload(std::as_bytes(std::span{vec_f32}));
    // confirm buffer byte match
    auto buffer_f32_data =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            *buffer_f32.get())
            .data()
            .contents();
    auto buffer_f32_data_cast = static_cast<float *>(buffer_f32_data);
    EXPECT_EQ(buffer_f32_data_cast[0], vec_f32[0]);
    EXPECT_EQ(buffer_f32_data_cast[1], vec_f32[1]);
    EXPECT_EQ(buffer_f32_data_cast[2], vec_f32[2]);

    // uint8 buffer
    auto buffer_uint8 = backend.allocate(3 * sizeof(uint8_t));
    EXPECT_EQ(buffer_uint8->size_bytes(), 3 * sizeof(uint8_t));

    const std::vector<uint8_t> vec_uint8 =
        std::vector<uint8_t>{1, 16, std::numeric_limits<uint8_t>::max()};
    buffer_uint8->upload(std::as_bytes(std::span{vec_uint8}));
    auto buffer_uint8_data =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            *buffer_uint8.get())
            .data()
            .contents();
    auto buffer_uint8_data_cast = static_cast<uint8_t *>(buffer_uint8_data);
    EXPECT_EQ(buffer_uint8_data_cast[0], vec_uint8[0]);
    EXPECT_EQ(buffer_uint8_data_cast[1], vec_uint8[1]);
    EXPECT_EQ(buffer_uint8_data_cast[2], vec_uint8[2]);
    // overflow
    buffer_uint8_data_cast[2] += 1;
    EXPECT_EQ(buffer_uint8_data_cast[2], 0);
}

// Test add

TEST(MetalBackendTest, Float32Add) {
    const size_t N = 1024;
    auto backend = compute::MetalBackend(std::filesystem::path{METALLIB_PATH});
    // float32 buffer
    auto abuffer_f32 = backend.allocate(compute::DType::Float32, N);
    std::vector<float> avec_f32 = std::vector<float>(N);
    for (size_t i = 0; i < N; i++) {
        avec_f32[i] = std::sin(std::numbers::pi / (i + 1));
    }
    abuffer_f32->upload(std::as_bytes(std::span{avec_f32}));
    auto bbuffer_f32 = backend.allocate(compute::DType::Float32, N);
    std::vector<float> bvec_f32 = std::vector<float>(N);
    for (size_t i = 0; i < N; i++) {
        bvec_f32[i] = std::sin(std::numbers::pi * 2 / (i + 1));
    }
    bbuffer_f32->upload(std::as_bytes(std::span{bvec_f32}));
    auto out = backend.allocate(compute::DType::Float32, N);
    auto session = backend.create_session();
    session->add(*abuffer_f32.get(), *bbuffer_f32.get(), *out.get(), N);
    session->synchronize();

    // check output
    auto out_data =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            *out.get())
            .data()
            .contents();
    auto out_data_f32 = static_cast<float *>(out_data);
    for (size_t i = 0; i < N; i++) {
        EXPECT_EQ(out_data_f32[i], avec_f32[i] + bvec_f32[i]);
    }
}

TEST(MetalBackendTest, Int8AddOverflow) {
    auto backend = compute::MetalBackend(std::filesystem::path{METALLIB_PATH});
    auto session = backend.create_session();

    // create uint8 buffer
    auto a = backend.allocate(compute::DType::Uint8, 16);
    auto b = backend.allocate(compute::DType::Uint8, 16);
    auto out = backend.allocate(compute::DType::Uint8, 16);
    // set data
    const std::vector<uint8_t> a_data{std::numeric_limits<uint8_t>::max(),
                                      2,
                                      3,
                                      4,
                                      5,
                                      6,
                                      7,
                                      8,
                                      9,
                                      10,
                                      11,
                                      12,
                                      13,
                                      14,
                                      15,
                                      16};
    a->upload(std::as_bytes(std::span{a_data}));

    const std::vector<uint8_t> b_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    b->upload(std::as_bytes(std::span{b_data}));
    session->add(*a.get(), *b.get(), *out.get(), a->size());
    session->synchronize();

    auto out_data =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            *out.get())
            .data()
            .contents();
    auto out_data_u8 = static_cast<uint8_t *>(out_data);
    EXPECT_EQ(out_data_u8[0], 0);
    for (size_t i = 1; i < a->size(); i++) {
        EXPECT_EQ(out_data_u8[i], a_data[i] + b_data[i]);
    }
}
