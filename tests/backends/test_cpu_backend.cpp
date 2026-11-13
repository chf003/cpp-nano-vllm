#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
#include "gtest/gtest.h"
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

// plain test not using parametrize
TEST(CPUBufferTest, Initialization) {
    compute::CPUBuffer buffer(compute::DType::Float32, 32);

    EXPECT_EQ(buffer.dtype(), compute::DType::Float32);
    EXPECT_EQ(buffer.size(), 32);
    EXPECT_EQ(buffer.size_bytes(), 32 * sizeof(float));
}

using TestCase = std::tuple<compute::DType, size_t, size_t>;

// test
class CPUBufferSizeTest : public ::testing::TestWithParam<TestCase> {};

// test initialization
TEST_P(CPUBufferSizeTest, Initialization) {
    auto [dtype, size, expected_size_bytes] = GetParam();
    compute::CPUBuffer buffer(dtype, size);

    EXPECT_EQ(buffer.dtype(), dtype);
    EXPECT_EQ(buffer.size(), size);
    EXPECT_EQ(buffer.size_bytes(), expected_size_bytes);
}

INSTANTIATE_TEST_SUITE_P(
    DifferentSizes, CPUBufferSizeTest,
    ::testing::Values(TestCase{compute::DType::Float32, 32, 32 * 4},
                      TestCase{compute::DType::Int32, 16, 16 * 4},
                      TestCase{compute::DType::Uint8, 128, 128}));

// test size overflow throws error
class CPUBufferSizeOverflowTest : public ::testing::TestWithParam<TestCase> {};

TEST_P(CPUBufferSizeOverflowTest, SizeOverflow) {
    auto [dtype, size, expected_size_bytes] = GetParam();

    EXPECT_THROW(compute::CPUBuffer buffer(dtype, size), std::overflow_error);
}

INSTANTIATE_TEST_SUITE_P(
    Float32Overflow, CPUBufferSizeOverflowTest,
    ::testing::Values(TestCase{
        compute::DType::Float32, std::numeric_limits<size_t>::max() / 4 + 1,
        (std::numeric_limits<size_t>::max() / 4 + 1) * 4}));

TEST(CPUBufferDataTest, DataLoad) {
    compute::CPUBuffer buffer(compute::DType::Float32, 16);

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
