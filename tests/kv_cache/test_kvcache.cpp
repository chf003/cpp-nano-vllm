#include "compute/backend_spec.hpp"
#include "compute/cpu_backend.hpp"
#include "kv_cache/kv_cache.hpp"
#include "scheduler/request.hpp"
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

class KVCacheManagerTest : public ::testing::Test {
  protected:
    compute::CPUBackend backend{compute::BackendSpec{}};
    kv_cache::KVCacheSpec spec{2, 4, 3, 8, compute::DType::Float32};
    // Five usable blocks plus the reserved padding block.
    kv_cache::KVCacheManager manager{spec, backend, 6};

    std::vector<kv_cache::BlockID>
    block_ids(const scheduler::Request &request) const {
        const auto blocks = manager.request_blocks(request).value();
        return {blocks.begin(), blocks.end()};
    }

    bool cache_tokens(scheduler::Request &request, size_t num_tokens) {
        if (!manager.reserve(request, num_tokens)) {
            return false;
        }
        // Simulate a completed model run to test the cache metadata.
        request.num_computed_tokens = num_tokens;
        manager.cache_computed_blocks(request);
        return true;
    }
};

TEST_F(KVCacheManagerTest, Initialization) {
    const auto &actual_spec = manager.spec();
    EXPECT_EQ(actual_spec.num_layers, 2);
    EXPECT_EQ(actual_spec.tokens_per_block, 4);
    EXPECT_EQ(actual_spec.num_kv_heads, 3);
    EXPECT_EQ(actual_spec.head_dim, 8);
    EXPECT_EQ(actual_spec.dtype, compute::DType::Float32);
    EXPECT_EQ(manager.num_total_blocks(), 6);
    EXPECT_EQ(manager.storage().num_blocks(), 6);
    EXPECT_EQ(manager.max_cache_tokens(), 20);
}

TEST_F(KVCacheManagerTest, AllocatedBytes) {
    // Includes padding: 2 layers * 6 blocks * 2 (K/V) * 4 tokens * 3 heads *
    // 8 dims * 4 bytes.
    EXPECT_EQ(manager.allocated_bytes(), 9216);

    size_t storage_bytes = 0;
    for (size_t layer_id = 0; layer_id < spec.num_layers; ++layer_id) {
        storage_bytes += manager.storage().get_layer(layer_id).nbytes();
    }
    EXPECT_EQ(manager.allocated_bytes(), storage_bytes);
}

TEST_F(KVCacheManagerTest, InitiallyOnlyUsableBlocksAreFree) {
    EXPECT_EQ(manager.num_free_blocks(), 5);
}

// Reservation.

TEST_F(KVCacheManagerTest, ReserveAllocatesWholeBlocks) {
    scheduler::Request request{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};

    ASSERT_TRUE(manager.reserve(request, 8));

    const auto ids = block_ids(request);
    ASSERT_EQ(ids.size(), 2);
    EXPECT_NE(ids[0], ids[1]);
    EXPECT_GT(ids[0], kv_cache::PADDING_BLOCK_ID);
    EXPECT_GT(ids[1], kv_cache::PADDING_BLOCK_ID);
    EXPECT_LT(ids[0], manager.num_total_blocks());
    EXPECT_LT(ids[1], manager.num_total_blocks());
    EXPECT_EQ(manager.num_free_blocks(), 3);
    EXPECT_EQ(manager.allocated_bytes(), 9216);
}

TEST_F(KVCacheManagerTest, ReserveRoundsUpPartialBlocks) {
    scheduler::Request request{1, {1, 2, 3, 4, 5}, 0};

    ASSERT_TRUE(manager.reserve(request, 5));
    EXPECT_EQ(block_ids(request).size(), 2);
    EXPECT_EQ(manager.num_free_blocks(), 3);
}

TEST_F(KVCacheManagerTest, ReserveUsesExistingCapacityWithinBlocks) {
    scheduler::Request request{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    ASSERT_TRUE(manager.reserve(request, 5));
    const auto original_ids = block_ids(request);

    EXPECT_TRUE(manager.reserve(request, 8));

    EXPECT_EQ(block_ids(request), original_ids);
    EXPECT_EQ(manager.num_free_blocks(), 3);
}

TEST_F(KVCacheManagerTest, ReserveAppendsOnlyMissingBlocks) {
    scheduler::Request request{1, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 0};
    ASSERT_TRUE(manager.reserve(request, 4));
    const auto original_ids = block_ids(request);
    ASSERT_EQ(original_ids.size(), 1);

    ASSERT_TRUE(manager.reserve(request, 9));

    const auto ids = block_ids(request);
    ASSERT_EQ(ids.size(), 3);
    EXPECT_EQ(ids[0], original_ids[0]);
    EXPECT_NE(ids[0], ids[1]);
    EXPECT_NE(ids[0], ids[2]);
    EXPECT_NE(ids[1], ids[2]);
    EXPECT_EQ(manager.num_free_blocks(), 2);
}

TEST_F(KVCacheManagerTest, ReserveFailurePreservesExistingAllocation) {
    scheduler::Request request{1, {}, 0};
    ASSERT_TRUE(manager.reserve(request, 4));
    const auto original_ids = block_ids(request);

    EXPECT_FALSE(manager.reserve(request, 24));
    EXPECT_EQ(block_ids(request), original_ids);
    EXPECT_EQ(manager.num_free_blocks(), 4);

    EXPECT_TRUE(manager.reserve(request, 20));
    EXPECT_EQ(block_ids(request).size(), 5);
    EXPECT_EQ(manager.num_free_blocks(), 0);
}

// Cache publication.

TEST_F(KVCacheManagerTest, CachePublishesOnlyFullBlocks) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7}, 0};
    ASSERT_TRUE(cache_tokens(source, 7));
    const auto source_ids = block_ids(source);
    ASSERT_EQ(source_ids.size(), 2);

    scheduler::Request probe{2, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 0};
    EXPECT_EQ(manager.reuse_cached_blocks(probe), 4);
    EXPECT_EQ(block_ids(probe), std::vector<kv_cache::BlockID>{source_ids[0]});
}

TEST_F(KVCacheManagerTest, CacheExtendsPublishedPrefix) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    scheduler::Request first_probe{2, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 0};

    ASSERT_TRUE(cache_tokens(source, 4));
    EXPECT_EQ(manager.reuse_cached_blocks(first_probe), 4);
    manager.free_request(first_probe);

    ASSERT_TRUE(cache_tokens(source, 8));
    scheduler::Request second_probe{3, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 0};
    EXPECT_EQ(manager.reuse_cached_blocks(second_probe), 8);
    EXPECT_EQ(block_ids(second_probe), block_ids(source));

    manager.free_request(source);
    manager.free_request(second_probe);
    EXPECT_EQ(manager.num_free_blocks(), 5);
}

TEST_F(KVCacheManagerTest, CacheHashIncludesPreviousPrefix) {
    scheduler::Request first{1, {1, 2, 3, 4, 9, 9, 9, 9}, 0};
    scheduler::Request second{2, {5, 6, 7, 8, 9, 9, 9, 9}, 0};
    ASSERT_TRUE(cache_tokens(first, 8));
    ASSERT_TRUE(cache_tokens(second, 8));

    const auto first_ids = block_ids(first);
    const auto second_ids = block_ids(second);
    ASSERT_EQ(first_ids.size(), 2);
    ASSERT_EQ(second_ids.size(), 2);
    EXPECT_NE(first_ids[1], second_ids[1]);
    EXPECT_EQ(manager.num_free_blocks(), 1);
}

// Prefix reuse and eviction.

TEST_F(KVCacheManagerTest, ReuseActivePrefixSharesBlocks) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    ASSERT_TRUE(cache_tokens(source, 8));
    scheduler::Request request{2, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 0};

    EXPECT_EQ(manager.reuse_cached_blocks(request), 8);
    EXPECT_EQ(block_ids(request), block_ids(source));
    EXPECT_EQ(manager.num_free_blocks(), 3);
}

TEST_F(KVCacheManagerTest, ReuseStopsAtFirstDifferentBlock) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 0};
    ASSERT_TRUE(cache_tokens(source, 12));
    const auto source_ids = block_ids(source);
    ASSERT_EQ(source_ids.size(), 3);
    scheduler::Request request{
        2, {1, 2, 3, 4, 90, 91, 92, 93, 9, 10, 11, 12, 13}, 0};

    EXPECT_EQ(manager.reuse_cached_blocks(request), 4);
    EXPECT_EQ(block_ids(request),
              std::vector<kv_cache::BlockID>{source_ids[0]});
}

TEST_F(KVCacheManagerTest, ReuseLeaveAtLeastOneBlocks) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    ASSERT_TRUE(cache_tokens(source, 8));
    scheduler::Request one_block{2, {1, 2, 3, 4}, 0};
    scheduler::Request two_blocks{3, {1, 2, 3, 4, 5, 6, 7, 8}, 0};

    EXPECT_EQ(manager.reuse_cached_blocks(one_block), 0);
    EXPECT_EQ(manager.reuse_cached_blocks(two_blocks), 4);
}

TEST_F(KVCacheManagerTest, ReuseDoesNotHitEvictedCache) {
    scheduler::Request source{1, {1, 2, 3, 4}, 0};
    ASSERT_TRUE(cache_tokens(source, 4));
    manager.free_request(source);

    scheduler::Request replacement{2, {}, 0};
    ASSERT_TRUE(manager.reserve(replacement, 20));
    scheduler::Request probe{3, {1, 2, 3, 4, 5}, 0};

    EXPECT_EQ(manager.reuse_cached_blocks(probe), 0);
    EXPECT_TRUE(block_ids(probe).empty());
    EXPECT_EQ(manager.num_free_blocks(), 0);
}

// Deduplication of newly computed blocks.

TEST_F(KVCacheManagerTest, DedupReusesActiveBlockAndReleasesNewBlock) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    ASSERT_TRUE(cache_tokens(source, 8));
    const auto source_ids = block_ids(source);
    ASSERT_EQ(source_ids.size(), 2);

    scheduler::Request request{2, {1, 2, 3, 4, 5, 6, 7}, 0};
    request.num_computed_tokens = manager.reuse_cached_blocks(request);
    ASSERT_EQ(request.num_computed_tokens, 4);
    ASSERT_TRUE(cache_tokens(request, 7));
    const auto original_ids = block_ids(request);
    ASSERT_EQ(original_ids.size(), 2);
    ASSERT_NE(original_ids[1], source_ids[1]);

    request.token_ids.push_back(8);
    ASSERT_TRUE(cache_tokens(request, 8));

    EXPECT_EQ(block_ids(request), source_ids);
    EXPECT_EQ(manager.num_free_blocks(), 3);
    manager.free_request(source);
    EXPECT_EQ(manager.num_free_blocks(), 3);
    manager.free_request(request);
    EXPECT_EQ(manager.num_free_blocks(), 5);
}

TEST_F(KVCacheManagerTest, DedupReusesIdleBlockAndReleasesNewBlock) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    ASSERT_TRUE(cache_tokens(source, 8));
    const auto source_ids = block_ids(source);

    scheduler::Request request{2, {1, 2, 3, 4, 5, 6, 7}, 0};
    request.num_computed_tokens = manager.reuse_cached_blocks(request);
    ASSERT_EQ(request.num_computed_tokens, 4);
    ASSERT_TRUE(cache_tokens(request, 7));
    EXPECT_NE(block_ids(request), source_ids);
    manager.free_request(source);
    ASSERT_EQ(manager.num_free_blocks(), 3);

    request.token_ids.push_back(8);
    ASSERT_TRUE(cache_tokens(request, 8));

    EXPECT_EQ(block_ids(request), source_ids);
    EXPECT_EQ(manager.num_free_blocks(), 3);
    manager.free_request(request);
    EXPECT_EQ(manager.num_free_blocks(), 5);
}

TEST_F(KVCacheManagerTest, DedupContinuesHashChainForFollowingBlocks) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    scheduler::Request request{2, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 0};
    ASSERT_TRUE(manager.reserve(source, 8));
    ASSERT_TRUE(manager.reserve(request, 12));
    const auto source_ids = block_ids(source);
    const auto original_ids = block_ids(request);
    ASSERT_EQ(source_ids.size(), 2);
    ASSERT_EQ(original_ids.size(), 3);
    ASSERT_NE(original_ids[0], source_ids[0]);
    ASSERT_TRUE(cache_tokens(source, 8));

    ASSERT_TRUE(cache_tokens(request, 12));

    const auto ids = block_ids(request);
    ASSERT_EQ(ids.size(), 3);
    EXPECT_EQ(ids[0], source_ids[0]);
    EXPECT_EQ(ids[1], source_ids[1]);
    EXPECT_EQ(ids[2], original_ids[2]);
    EXPECT_EQ(manager.num_free_blocks(), 2);

    scheduler::Request probe{3, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}, 0};
    EXPECT_EQ(manager.reuse_cached_blocks(probe), 12);
    EXPECT_EQ(block_ids(probe), ids);
}

// Request release.

TEST_F(KVCacheManagerTest, FreeReturnsUnpublishedBlocks) {
    scheduler::Request request{1, {1, 2, 3, 4, 5}, 0};
    ASSERT_TRUE(manager.reserve(request, 5));
    ASSERT_EQ(manager.num_free_blocks(), 3);

    manager.free_request(request);

    EXPECT_EQ(manager.num_free_blocks(), 5);
    EXPECT_FALSE(manager.request_blocks(request).has_value());
}

TEST_F(KVCacheManagerTest, FreePreservesCachedBlocksForReuse) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    ASSERT_TRUE(cache_tokens(source, 8));
    const auto source_ids = block_ids(source);

    manager.free_request(source);

    ASSERT_EQ(manager.num_free_blocks(), 5);
    scheduler::Request request{2, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 0};
    EXPECT_EQ(manager.reuse_cached_blocks(request), 8);
    EXPECT_EQ(block_ids(request), source_ids);
    EXPECT_EQ(manager.num_free_blocks(), 3);
}

TEST_F(KVCacheManagerTest, FreeSharedBlocksWaitsForLastRequest) {
    scheduler::Request source{1, {1, 2, 3, 4, 5, 6, 7, 8}, 0};
    ASSERT_TRUE(cache_tokens(source, 8));
    const auto source_ids = block_ids(source);
    scheduler::Request request{2, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 0};
    ASSERT_EQ(manager.reuse_cached_blocks(request), 8);

    manager.free_request(source);

    EXPECT_EQ(manager.num_free_blocks(), 3);
    EXPECT_EQ(block_ids(request), source_ids);
    manager.free_request(request);
    EXPECT_EQ(manager.num_free_blocks(), 5);
}

} // namespace
