#include "compute/backend_spec.hpp"
#include "compute/cpu_backend.hpp"
#include "kv_cache/kv_cache.hpp"
#include "gtest/gtest.h"
#include <array>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

class KVCacheStorageTest : public ::testing::Test {
  protected:
    compute::CPUBackend backend{compute::BackendSpec{}};
    kv_cache::KVCacheSpec spec{2, 2, 3, 4, compute::DType::Float32};
    kv_cache::KVCacheStorage storage{spec, backend, 3};
};

TEST_F(KVCacheStorageTest, Initialization) {
    EXPECT_EQ(storage.num_blocks(), 3);
    // EXPECT_EQ(storage.spec().num_layers, spec.num_layers);
    // EXPECT_EQ(storage.spec().tokens_per_block, spec.tokens_per_block);
    // EXPECT_EQ(storage.spec().num_kv_heads, spec.num_kv_heads);
    // EXPECT_EQ(storage.spec().head_dim, spec.head_dim);
    // EXPECT_EQ(storage.spec().dtype, spec.dtype);
    // EXPECT_EQ(storage.allocated_bytes(), 1152);

    const std::vector<size_t> expected_shape{3, 2, 2, 3, 4};
    for (size_t layer_id = 0; layer_id < spec.num_layers; ++layer_id) {
        const auto layer = storage.get_layer(layer_id);
        EXPECT_EQ(layer.shape(), expected_shape);
        EXPECT_EQ(layer.dtype(), compute::DType::Float32);
        EXPECT_EQ(layer.backend(), compute::BackendKind::CPU);
        EXPECT_EQ(layer.nbytes(), 576);
    }
}

TEST_F(KVCacheStorageTest, BlockView) {
    const auto layer = storage.get_layer(1);
    const std::vector<size_t> expected_shape{2, 2, 3, 4};
    for (size_t block_id = 0; block_id < storage.num_blocks(); ++block_id) {
        const auto block = storage.get_block(1, block_id);
        EXPECT_EQ(block.shape(), expected_shape);
        EXPECT_EQ(block.dtype(), compute::DType::Float32);
        EXPECT_EQ(block.nbytes(), 192);
        EXPECT_EQ(block.byte_offset(), block_id * 192);
        EXPECT_EQ(&block.data(), &layer.data());
    }
}

TEST_F(KVCacheStorageTest, KeyAndValueViews) {
    const auto key = storage.get_key_block(1, 2);
    const auto value = storage.get_value_block(1, 2);
    const std::vector<size_t> expected_shape{2, 3, 4};

    EXPECT_EQ(key.shape(), expected_shape);
    EXPECT_EQ(value.shape(), expected_shape);
    EXPECT_EQ(key.dtype(), compute::DType::Float32);
    EXPECT_EQ(value.dtype(), compute::DType::Float32);
    EXPECT_EQ(key.nbytes(), 96);
    EXPECT_EQ(value.nbytes(), 96);
    EXPECT_EQ(key.byte_offset(), 384);
    EXPECT_EQ(value.byte_offset(), 480);
    EXPECT_EQ(&key.data(), &value.data());
}

TEST_F(KVCacheStorageTest, ViewsShareStorageWithoutOverwritingOtherBlocks) {
    auto other_layer = storage.get_layer(0);
    other_layer.upload<compute::DType::Float32>(std::vector<float>(144, -1));
    auto layer = storage.get_layer(1);
    std::vector<float> initial(144);
    std::iota(initial.begin(), initial.end(), 1.0f);
    layer.upload<compute::DType::Float32>(initial);

    auto key = storage.get_key_block(1, 2);
    auto value = storage.get_value_block(1, 2);
    const std::array<float, 1> key_update{1000};
    const std::array<float, 1> value_update{2000};
    key.upload<compute::DType::Float32>(key_update);
    value.upload<compute::DType::Float32>(value_update);

    // Block 2 starts at element 96; its values start at element 120.
    initial[96] = 1000;
    initial[120] = 2000;
    std::vector<float> actual(144);
    storage.get_layer(1).download<compute::DType::Float32>(actual);
    EXPECT_EQ(actual, initial);

    storage.get_layer(0).download<compute::DType::Float32>(actual);
    EXPECT_EQ(actual, std::vector<float>(144, -1));
}

TEST_F(KVCacheStorageTest, RejectsInvalidLayer) {
    const size_t invalid_layer = spec.num_layers;
    EXPECT_THROW(storage.get_layer(invalid_layer), std::out_of_range);
    EXPECT_THROW(storage.get_block(invalid_layer, 0), std::out_of_range);
    EXPECT_THROW(storage.get_key_block(invalid_layer, 0), std::out_of_range);
    EXPECT_THROW(storage.get_value_block(invalid_layer, 0), std::out_of_range);
}

TEST_F(KVCacheStorageTest, RejectsInvalidBlock) {
    const size_t invalid_block = storage.num_blocks();
    EXPECT_THROW(storage.get_block(0, invalid_block), std::out_of_range);
    EXPECT_THROW(storage.get_key_block(0, invalid_block), std::out_of_range);
    EXPECT_THROW(storage.get_value_block(0, invalid_block), std::out_of_range);
}

} // namespace
