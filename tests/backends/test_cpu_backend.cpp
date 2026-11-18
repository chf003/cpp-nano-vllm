#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
#include "gtest/gtest.h"
#include <bit>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

// plain test not using parametrize
TEST(CPUBufferTest, Initialization) {
    compute::CPUBuffer buffer(32);

    EXPECT_EQ(buffer.size_bytes(), 32);
    EXPECT_EQ(buffer.as_span().size_bytes(), 32);
}

// test
class CPUBufferSizeTest : public ::testing::TestWithParam<size_t> {};

// test initialization
TEST_P(CPUBufferSizeTest, Initialization) {
    const size_t byte_size = GetParam();
    compute::CPUBuffer buffer(byte_size);

    EXPECT_EQ(buffer.size_bytes(), byte_size);
    EXPECT_EQ(buffer.as_span().size_bytes(), byte_size);
}

INSTANTIATE_TEST_SUITE_P(
    DifferentSizes, CPUBufferSizeTest,
    ::testing::Values(size_t{128}, size_t{64}, size_t{17}));

TEST(CPUBufferDataTest, DataLoad) {
    compute::CPUBuffer buffer(16 * sizeof(float));

    // test upload data
    std::vector<float> vec(16);
    for (int i = 0; i < 16; i++) {
        vec[i] = i;
    }

    std::span<const std::byte> vec_ref = std::as_bytes(std::span{vec});
    buffer.upload(vec_ref);

    // test read buffer data
    const compute::CPUBuffer &const_buffer = buffer;
    const std::byte *const_data = const_buffer.data();
    for (int i = 0; i < 16; i++) {
        uint32_t temp = (static_cast<uint32_t>(const_data[4 * i + 3]) << 24) |
                        (static_cast<uint32_t>(const_data[4 * i + 2]) << 16) |
                        (static_cast<uint32_t>(const_data[4 * i + 1]) << 8) |
                        (static_cast<uint32_t>(const_data[4 * i]));
        EXPECT_EQ(std::bit_cast<float>(temp), vec[i]);
    }

    // test download
    std::vector<float> vec_dst(16);
    std::span<std::byte> vec_mut_ref =
        std::as_writable_bytes(std::span{vec_dst});

    buffer.download(vec_mut_ref);

    for (int i = 0; i < 16; i++) {
        EXPECT_EQ(vec_dst[i], vec[i]);
        EXPECT_EQ(vec_mut_ref[i], vec_ref[i]);
    }

    // test modify the buffer data in place
    std::byte *data = buffer.data();
    data[0] = std::byte{0b1111'1111};

    EXPECT_EQ(const_data[0], std::byte{0b1111'1111});
}

// test cpu add
TEST(CPUKernelTest, Float32Addition) {
    auto backend = compute::CPUBackend();
    auto session = backend.create_session();

    // create f32 buffer
    auto a = compute::CPUBuffer(compute::DType::Float32, 16);
    auto b = compute::CPUBuffer(compute::DType::Float32, 16);
    auto out = compute::CPUBuffer(compute::DType::Float32, 16);
    // set data
    const std::vector<float> a_data{1, 2,  3,  4,  5,  6,  7,  8,
                                    9, 10, 11, 12, 13, 14, 15, 16};
    a.upload(std::as_bytes(std::span{a_data}));

    const std::vector<float> b_data{1, 2,  3,  4,  5,  6,  7,  8,
                                    9, 10, 11, 12, 13, 14, 15, 16};
    b.upload(std::as_bytes(std::span{b_data}));

    session->add(a, b, out, a.size());
    // check output
    const auto out_span = out.as_span<compute::DType::Float32>();
    for (size_t i = 0; i < 16; i++) {
        EXPECT_EQ(out_span[i], 2 * (i + 1));
    }
}

TEST(CPUKernelTest, Int32Addition) {
    auto backend = compute::CPUBackend();
    auto session = backend.create_session();

    // create int32 buffer
    auto a = compute::CPUBuffer(compute::DType::Int32, 16);
    auto b = compute::CPUBuffer(compute::DType::Int32, 16);
    auto out = compute::CPUBuffer(compute::DType::Int32, 16);
    // set data
    const std::vector<int32_t> a_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    a.upload(std::as_bytes(std::span{a_data}));

    const std::vector<int32_t> b_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    b.upload(std::as_bytes(std::span{b_data}));

    session->add(a, b, out, a.size());
    // check output
    const auto out_span = out.as_span<compute::DType::Int32>();
    for (size_t i = 0; i < 16; i++) {
        EXPECT_EQ(out_span[i], 2 * (static_cast<int32_t>(i) + 1));
    }
}

TEST(CPUKernelTest, Uint8Addition) {
    auto backend = compute::CPUBackend();
    auto session = backend.create_session();

    // create uint8 buffer
    auto a = compute::CPUBuffer(compute::DType::Uint8, 16);
    auto b = compute::CPUBuffer(compute::DType::Uint8, 16);
    auto out = compute::CPUBuffer(compute::DType::Uint8, 16);
    // set data
    const std::vector<uint8_t> a_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    a.upload(std::as_bytes(std::span{a_data}));

    const std::vector<uint8_t> b_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    b.upload(std::as_bytes(std::span{b_data}));

    session->add(a, b, out, a.size());
    // check output
    const auto out_span = out.as_span<compute::DType::Uint8>();
    for (size_t i = 0; i < 16; i++) {
        EXPECT_EQ(out_span[i], 2 * (static_cast<uint8_t>(i) + 1));
    }

    // check overflow
    auto a_span = a.as_span<compute::DType::Uint8>();
    a_span[0] = std::numeric_limits<uint8_t>::max();
    session->add(a, b, out, a.size());
    EXPECT_EQ(out_span[0], 0);
}
