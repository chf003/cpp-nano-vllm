#include "compute/backend.hpp"
#include "compute/backend_spec.hpp"
#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "compute/tensor.hpp"
#include "gtest/gtest.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

TEST(TensorTest, InitializationCPU) {
    // cpu buffer
    auto backend = compute::CPUBackend(compute::BackendSpec{});
    auto buffer = backend.allocate(16 * sizeof(float));
    std::shared_ptr<compute::Buffer> shared_buffer = std::move(buffer);
    auto tensor = compute::Tensor(shared_buffer, std::vector<size_t>{2, 2, 4},
                                  compute::DType::Float32);
    // check tensor buffer type
    auto &data = tensor.data();
    EXPECT_EQ(typeid(data), typeid(compute::CPUBuffer));
    auto expected_stride = std::vector<size_t>{8, 4, 1};
    EXPECT_EQ(tensor.stride(), expected_stride);
    EXPECT_EQ(tensor.dtype(), compute::DType::Float32);
    EXPECT_EQ(tensor.nbytes(), 16 * sizeof(float));
}

TEST(TensorTest, InitializationMetal) {
    // metal buffer
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto buffer = backend.allocate(16 * sizeof(float));
    std::shared_ptr<compute::Buffer> shared_buffer = std::move(buffer);
    auto tensor = compute::Tensor(shared_buffer, std::vector<size_t>{4, 4},
                                  compute::DType::Float32);
    // check tensor buffer type
    auto &data = tensor.data();
    EXPECT_EQ(typeid(data), typeid(compute::MetalBuffer));
    auto expected_stride = std::vector<size_t>{4, 1};
    EXPECT_EQ(tensor.stride(), expected_stride);
    EXPECT_EQ(tensor.dtype(), compute::DType::Float32);
    EXPECT_EQ(tensor.nbytes(), 16 * sizeof(float));
}

TEST(TensorTest, Index) {
    // metal buffer
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto buffer = backend.allocate(16 * sizeof(float));

    std::vector<float> vec(16);
    std::iota(vec.begin(), vec.end(), 1);
    buffer->upload(std::as_bytes(std::span{vec}));

    std::shared_ptr<compute::Buffer> shared_buffer = std::move(buffer);
    auto tensor = compute::Tensor(shared_buffer, std::vector<size_t>{4, 4},
                                  compute::DType::Float32);

    // check tensor buffer type
    auto &data = tensor.data();
    EXPECT_EQ(typeid(data), typeid(compute::MetalBuffer));
    auto expected_stride = std::vector<size_t>{4, 1};
    EXPECT_EQ(tensor.stride(), expected_stride);
    EXPECT_EQ(tensor.dtype(), compute::DType::Float32);
    EXPECT_EQ(tensor.nbytes(), 16 * sizeof(float));
    for (size_t i = 0; i < tensor.shape()[0]; i++) {
        for (size_t j = 0; j < tensor.shape()[1]; j++) {
            auto indices = std::vector<size_t>{i, j};
            EXPECT_EQ(tensor.at<compute::DType::Float32>(std::span{indices}),
                      vec[i * tensor.shape()[1] + j]);
        }
    }
}

TEST(TensorTest, Reshape) {
    // metal buffer
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto buffer = backend.allocate(16 * sizeof(float));

    std::vector<float> vec(16);
    std::iota(vec.begin(), vec.end(), 1);
    buffer->upload(std::as_bytes(std::span{vec}));

    std::shared_ptr<compute::Buffer> shared_buffer = std::move(buffer);
    auto tensor = compute::Tensor(shared_buffer, std::vector<size_t>{2, 2, 4},
                                  compute::DType::Float32);
    // reshape to [4,4]
    auto new_tensor = tensor.reshape(std::vector<size_t>{4, 4});
    EXPECT_EQ(new_tensor.dtype(), tensor.dtype());
    auto expected_shape = std::vector<size_t>{4, 4};
    EXPECT_EQ(new_tensor.shape(), expected_shape);
    // new tensor [1, 2] = 7, [2, 3] = 12
    EXPECT_EQ(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 2>{1, 2}), 7);
    EXPECT_EQ(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 2>{2, 3}),
        12);
    EXPECT_TRUE(new_tensor.is_continuous());
}

TEST(TensorTest, Permute) {
    // metal buffer
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto buffer = backend.allocate(16 * sizeof(float));

    std::vector<float> vec(16);
    std::iota(vec.begin(), vec.end(), 1);
    buffer->upload(std::as_bytes(std::span{vec}));

    std::shared_ptr<compute::Buffer> shared_buffer = std::move(buffer);
    auto tensor = compute::Tensor(shared_buffer, std::vector<size_t>{2, 2, 4},
                                  compute::DType::Float32);
    // permute to [2,0,1]
    auto new_tensor = tensor.permute(std::vector<size_t>{2, 0, 1});
    EXPECT_EQ(new_tensor.dtype(), tensor.dtype());
    EXPECT_EQ(new_tensor.shape().size(), tensor.shape().size());
    auto expected_shape = std::vector<size_t>{4, 2, 2};
    EXPECT_EQ(new_tensor.shape(), expected_shape);
    // new tensor [2,1,1] = 15, [0,1,0] = 9
    EXPECT_EQ(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 3>{2, 1, 1}),
        15);
    EXPECT_EQ(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 3>{0, 1, 0}),
        9);
    EXPECT_ANY_THROW(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 3>{0, 1, 2}));
    EXPECT_FALSE(new_tensor.is_continuous());
}

TEST(TensorTest, Select) {
    // metal buffer
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto buffer = backend.allocate(16 * sizeof(float));

    std::vector<float> vec(16);
    std::iota(vec.begin(), vec.end(), 1);
    buffer->upload(std::as_bytes(std::span{vec}));

    std::shared_ptr<compute::Buffer> shared_buffer = std::move(buffer);
    auto tensor = compute::Tensor(shared_buffer, std::vector<size_t>{2, 2, 4},
                                  compute::DType::Float32);
    // select dimension 1, index 1
    auto new_tensor = tensor.select(1, 1);
    EXPECT_EQ(new_tensor.dtype(), tensor.dtype());
    EXPECT_EQ(new_tensor.shape().size(), tensor.shape().size() - 1);
    auto expected_shape = std::vector<size_t>{2, 4};
    EXPECT_EQ(new_tensor.shape(), expected_shape);
    // new tensor [0, 2] = 7, [1, 3] = 16
    EXPECT_EQ(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 2>{0, 2}), 7);
    EXPECT_EQ(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 2>{1, 3}),
        16);
    EXPECT_FALSE(new_tensor.is_continuous());
}

TEST(TensorTest, Narrow) {
    // metal buffer
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto buffer = backend.allocate(16 * sizeof(float));

    std::vector<float> vec(16);
    std::iota(vec.begin(), vec.end(), 1);
    buffer->upload(std::as_bytes(std::span{vec}));

    std::shared_ptr<compute::Buffer> shared_buffer = std::move(buffer);
    auto tensor = compute::Tensor(shared_buffer, std::vector<size_t>{2, 2, 4},
                                  compute::DType::Float32);
    // narrow dim2,  1:3
    auto new_tensor = tensor.narrow(2, 1, 2);
    EXPECT_EQ(new_tensor.dtype(), tensor.dtype());
    EXPECT_EQ(new_tensor.shape().size(), tensor.shape().size());
    auto expected_shape = std::vector<size_t>{2, 2, 2};
    EXPECT_EQ(new_tensor.shape(), expected_shape);
    // new tensor [1, 1, 1] = 15, [0, 1, 0] = 7
    EXPECT_EQ(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 3>{1, 1, 1}),
        15);
    EXPECT_EQ(
        new_tensor.at<compute::DType::Float32>(std::array<size_t, 3>{0, 1, 0}),
        6);
    EXPECT_FALSE(new_tensor.is_continuous());
}

TEST(TensorTest, Empty) {
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto shape = std::vector<size_t>{2, 2, 4};
    auto tensor = compute::Tensor::empty(backend, std::move(shape),
                                         compute::DType::Float32);
    auto expected_shape = std::vector<size_t>{2, 2, 4};
    EXPECT_EQ(expected_shape, tensor.shape());
    EXPECT_EQ(tensor.dtype(), compute::DType::Float32);
    EXPECT_EQ(
        tensor.at<compute::DType::Float32>(std::array<size_t, 3>{0, 0, 0}),
        0.0f);
}

TEST(TensorTest, u8) {
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto shape = std::vector<size_t>{2, 2, 4};
    auto tensor = compute::Tensor::empty(backend, std::move(shape),
                                         compute::DType::Uint8);
    EXPECT_EQ(tensor.data().size_bytes(), 16);

    std::vector<uint8_t> vec(16);
    std::iota(vec.begin(), vec.end(), 1);
    tensor.data().upload(std::as_bytes(std::span{vec}));
    EXPECT_EQ(tensor.at<compute::DType::Uint8>(std::array<size_t, 3>{1, 1, 2}),
              15);

    auto new_tensor = tensor.select(1, 1);
    EXPECT_EQ(new_tensor.dtype(), tensor.dtype());
    EXPECT_EQ(new_tensor.at<compute::DType::Uint8>(std::array<size_t, 2>{0, 2}),
              7);
}

TEST(TensorTest, upload) {
    // metal buffer
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto buffer = backend.allocate(16 * sizeof(float));

    std::vector<float> vec(16);
    std::iota(vec.begin(), vec.end(), 1);
    buffer->upload(std::as_bytes(std::span{vec}));

    std::shared_ptr<compute::Buffer> shared_buffer = std::move(buffer);
    auto tensor = compute::Tensor(shared_buffer, std::vector<size_t>{2, 2, 4},
                                  compute::DType::Float32);
    // partial upload
    std::array<float, 4> data{0, 0, 0, 0};
    tensor.upload<compute::DType::Float32>(data);
    for (size_t i = 0; i < 4; i++) {
        EXPECT_EQ(
            tensor.at<compute::DType::Float32>(std::array<size_t, 3>{0, 0, i}),
            data[i]);
    }
}

TEST(TensorTest, PartialUploadHonorsTensorOffset) {
    compute::CPUBackend backend{compute::BackendSpec{}};
    std::shared_ptr<compute::Buffer> buffer =
        backend.allocate(8 * sizeof(float));
    const std::array<float, 8> initial{1, 2, 3, 4, 5, 6, 7, 8};
    buffer->upload(std::as_bytes(std::span{initial}));
    compute::Tensor tensor(buffer, {4}, compute::DType::Float32, 2);

    const std::array<float, 2> update{42, 43};
    tensor.upload<compute::DType::Float32>(update, 1);

    std::array<float, 8> actual{};
    buffer->download(std::as_writable_bytes(std::span{actual}));
    const std::array<float, 8> expected{1, 2, 3, 42, 43, 6, 7, 8};
    EXPECT_EQ(actual, expected);
}

TEST(TensorTest, UploadChecksTensorBounds) {
    compute::CPUBackend backend{compute::BackendSpec{}};
    std::shared_ptr<compute::Buffer> buffer =
        backend.allocate(8 * sizeof(float));
    compute::Tensor tensor(buffer, {4}, compute::DType::Float32, 2);
    const std::array<float, 4> data{1, 2, 3, 4};

    EXPECT_THROW(tensor.upload<compute::DType::Float32>(data, 1),
                 std::invalid_argument);
    EXPECT_THROW(tensor.upload<compute::DType::Float32>(
                     data, std::numeric_limits<size_t>::max()),
                 std::invalid_argument);
    const std::span<const float> empty;
    EXPECT_NO_THROW(tensor.upload<compute::DType::Float32>(empty, 4));
    EXPECT_THROW(tensor.upload<compute::DType::Float32>(empty, 5),
                 std::invalid_argument);
}

TEST(TensorTest, Download) {
    compute::MetalBackend backend{compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    }};
    auto tensor = compute::Tensor::empty(backend, {4}, compute::DType::Float32);
    const std::array<float, 4> initial{1, 2, 3, 4};
    tensor.data().upload(std::as_bytes(std::span{initial}));

    std::array<float, 4> actual{};
    tensor.download<compute::DType::Float32>(actual);
    EXPECT_EQ(actual, initial);
}

TEST(TensorTest, PartialDownloadHonorsTensorOffset) {
    compute::CPUBackend backend{compute::BackendSpec{}};
    std::shared_ptr<compute::Buffer> buffer =
        backend.allocate(8 * sizeof(float));
    const std::array<float, 8> initial{1, 2, 3, 4, 5, 6, 7, 8};
    buffer->upload(std::as_bytes(std::span{initial}));
    const compute::Tensor tensor(buffer, {4}, compute::DType::Float32, 2);

    std::array<float, 2> actual{};
    tensor.download<compute::DType::Float32>(actual, 2);
    const std::array<float, 2> expected{5, 6};
    EXPECT_EQ(actual, expected);
}

TEST(TensorTest, DownloadChecksTensorBounds) {
    compute::CPUBackend backend{compute::BackendSpec{}};
    std::shared_ptr<compute::Buffer> buffer =
        backend.allocate(8 * sizeof(float));
    const compute::Tensor tensor(buffer, {4}, compute::DType::Float32, 2);
    std::array<float, 4> data{};

    EXPECT_THROW(tensor.download<compute::DType::Float32>(data, 1),
                 std::invalid_argument);
    EXPECT_THROW(tensor.download<compute::DType::Float32>(
                     data, std::numeric_limits<size_t>::max()),
                 std::invalid_argument);
    const std::span<float> empty;
    EXPECT_NO_THROW(tensor.download<compute::DType::Float32>(empty, 4));
    EXPECT_THROW(tensor.download<compute::DType::Float32>(empty, 5),
                 std::invalid_argument);
}

TEST(TensorTest, as_span) {
    auto backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    });
    auto buffer = backend.allocate(16);
    auto tensor =
        compute::Tensor(std::move(buffer), {4}, compute::DType::Uint8, 3);
    tensor.upload<compute::DType::Uint8>(std::vector<uint8_t>{1, 2, 3});
    auto span = tensor.as_span<compute::DType::Uint8>();
    EXPECT_EQ(span[0], 1);
    EXPECT_EQ(span[1], 2);
    EXPECT_EQ(span[2], 3);

    std::vector<uint8_t> dst = std::vector<uint8_t>(16);
    tensor.data().download(std::as_writable_bytes(std::span{dst}));
    EXPECT_EQ(dst[3], 1);
    EXPECT_EQ(dst[4], 2);
    EXPECT_EQ(dst[5], 3);
}
