#pragma once

#include "compute/dtype.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
namespace kv_cache {
// token id 32 bit unsigned integer
using TokenID = u32;
// physical block id
using BlockID = u32;
const u32 PADDING_BLOCK_ID = 0;

struct KVCacheBlock {
    // 1. ref_count = 0; block_hash = null -> initial state, in free list, not
    // in cache list, can be allocated.
    // 2. ref_count = 0; block_hash!=null -> request released. in free list,
    // also in cache list, can be allocated.
    // 3. ref_count>0, block_hash = null -> block owned by a request, but not in
    // cache, not computed yet.
    // 4. ref_count>0, block_hash!=null -> block owned by a request, also in
    // cache, sharable by other requests.

    // physical block id
    BlockID block_id;
    std::optional<size_t> block_hash;
    // reference count
    size_t ref_count = 0;

    void reset() {
        block_hash = std::nullopt;
        ref_count = 0;
    }
};

/** Block Hashing */

constexpr size_t FNV_OFFSET = 14695981039346656037ULL;
constexpr size_t FNV_PRIME = 1099511628211ULL;

size_t hash_token_id(const TokenID token_id, size_t prev = FNV_OFFSET);
size_t hash_block(std::span<const TokenID> block_token_ids,
                  size_t prev = FNV_OFFSET);

} // namespace kv_cache
