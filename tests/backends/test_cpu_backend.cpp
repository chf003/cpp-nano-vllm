#include "compute/backend_spec.hpp"
#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
#include "compute/tensor.hpp"
#include "gtest/gtest.h"
#include <array>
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
    EXPECT_EQ(buffer.as_span(0, buffer.size_bytes()).size_bytes(), 32);
}

// test
class CPUBufferSizeTest : public ::testing::TestWithParam<size_t> {};

// test initialization
TEST_P(CPUBufferSizeTest, Initialization) {
    const size_t byte_size = GetParam();
    compute::CPUBuffer buffer(byte_size);

    EXPECT_EQ(buffer.size_bytes(), byte_size);
    EXPECT_EQ(buffer.as_span(0, buffer.size_bytes()).size_bytes(), byte_size);
}

INSTANTIATE_TEST_SUITE_P(DifferentSizes, CPUBufferSizeTest,
                         ::testing::Values(size_t{128}, size_t{64},
                                           size_t{17}));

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
    auto backend = compute::CPUBackend(compute::BackendSpec{});
    auto session = backend.create_session();

    // create f32 tensors
    auto a = compute::Tensor::empty(backend, {16}, compute::DType::Float32);
    auto b = compute::Tensor::empty(backend, {16}, compute::DType::Float32);
    auto out = compute::Tensor::empty(backend, {16}, compute::DType::Float32);
    // set data
    const std::vector<float> a_data{1, 2,  3,  4,  5,  6,  7,  8,
                                    9, 10, 11, 12, 13, 14, 15, 16};
    a.upload<compute::DType::Float32>(a_data);

    const std::vector<float> b_data{1, 2,  3,  4,  5,  6,  7,  8,
                                    9, 10, 11, 12, 13, 14, 15, 16};
    b.upload<compute::DType::Float32>(b_data);

    session->add(a, b, out);
    // check output
    std::vector<float> out_data(16);
    out.download<compute::DType::Float32>(out_data);
    for (size_t i = 0; i < 16; i++) {
        EXPECT_EQ(out_data[i], 2 * (i + 1));
    }
}

TEST(CPUKernelTest, Int32Addition) {
    auto backend = compute::CPUBackend(compute::BackendSpec{});
    auto session = backend.create_session();

    // create int32 tensors
    auto a = compute::Tensor::empty(backend, {16}, compute::DType::Int32);
    auto b = compute::Tensor::empty(backend, {16}, compute::DType::Int32);
    auto out = compute::Tensor::empty(backend, {16}, compute::DType::Int32);
    // set data
    const std::vector<int32_t> a_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    a.upload<compute::DType::Int32>(a_data);

    const std::vector<int32_t> b_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    b.upload<compute::DType::Int32>(b_data);

    session->add(a, b, out);
    // check output
    std::vector<int32_t> out_data(16);
    out.download<compute::DType::Int32>(out_data);
    for (size_t i = 0; i < 16; i++) {
        EXPECT_EQ(out_data[i], 2 * (static_cast<int32_t>(i) + 1));
    }
}

TEST(CPUKernelTest, Uint8Addition) {
    auto backend = compute::CPUBackend(compute::BackendSpec{});
    auto session = backend.create_session();

    // create uint8 tensors
    auto a = compute::Tensor::empty(backend, {16}, compute::DType::Uint8);
    auto b = compute::Tensor::empty(backend, {16}, compute::DType::Uint8);
    auto out = compute::Tensor::empty(backend, {16}, compute::DType::Uint8);
    // set data
    const std::vector<uint8_t> a_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    a.upload<compute::DType::Uint8>(a_data);

    const std::vector<uint8_t> b_data{1, 2,  3,  4,  5,  6,  7,  8,
                                      9, 10, 11, 12, 13, 14, 15, 16};
    b.upload<compute::DType::Uint8>(b_data);

    session->add(a, b, out);
    // check output
    std::vector<uint8_t> out_data(16);
    out.download<compute::DType::Uint8>(out_data);
    for (size_t i = 0; i < 16; i++) {
        EXPECT_EQ(out_data[i], 2 * (static_cast<uint8_t>(i) + 1));
    }

    // check overflow
    const std::array<uint8_t, 1> update{std::numeric_limits<uint8_t>::max()};
    a.upload<compute::DType::Uint8>(update);
    session->add(a, b, out);
    out.download<compute::DType::Uint8>(out_data);
    EXPECT_EQ(out_data[0], 0);
}
