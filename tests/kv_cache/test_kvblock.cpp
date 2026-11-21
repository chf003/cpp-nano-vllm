#include "kv_cache/kv_block.hpp"
#include "gtest/gtest.h"
#include <cstddef>
#include <span>
#include <vector>

TEST(KVCacheBlock, Hashing) {
    std::vector<kv_cache::TokenID> token_ids = {1, 2, 3, 4, 1, 2, 3, 4};
    size_t tokens_per_block = 4;
    size_t hash1 = kv_cache::hash_block(std::span{token_ids}.subspan(0, 4));
    size_t hash2 =
        kv_cache::hash_block(std::span{token_ids}.subspan(4, 4), hash1);
    EXPECT_NE(hash1, hash2);
}
