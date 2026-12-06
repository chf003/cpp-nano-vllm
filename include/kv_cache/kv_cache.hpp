#pragma once
#include "compute/backend.hpp"
#include "engine/engine_spec.hpp"
#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "scheduler/request.hpp"
#include <cstddef>
#include <deque>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace kv_cache {

class KVCacheStorage {
  public:
    explicit KVCacheStorage(KVCacheSpec spec, compute::Backend &backend,
                            size_t num_blocks);
    compute::Tensor get_block(size_t layer_id, size_t block_id) const;
    compute::Tensor get_key_block(size_t layer_id, size_t block_id) const;
    compute::Tensor get_value_block(size_t layer_id, size_t block_id) const;
    compute::Tensor get_layer(size_t layer_id) const;
    const KVCacheSpec &spec() const { return _spec; }

    size_t num_blocks() const noexcept { return _num_blocks; }

  private:
    // [num_blocks, 2, block_tokens, kv_heads, head_dim] per layer
    // 0 = key, 1 = value
    std::vector<compute::Tensor> _layers;
    size_t _num_blocks;
    KVCacheSpec _spec;
};

// KV cache manager: owns kv cache storage,
// manage free blocks, allocated blocks
class KVCacheManager {
  public:
    KVCacheManager(KVCacheSpec spec, compute::Backend &backend,
                   size_t num_blocks);
    // delete copy constructor
    KVCacheManager(const KVCacheManager &) = delete;
    KVCacheManager &operator=(const KVCacheManager &) = delete;

    // reuse shared prefix blocks
    size_t reuse_cached_blocks(const scheduler::Request &request);

    // ensure sufficient blocks, not responsible for prefix cache
    bool reserve(const scheduler::Request &request, size_t num_target_tokens);

    // called after model run
    // register new blocks
    void cache_computed_blocks(const scheduler::Request &request);

    void free_request(const scheduler::Request &request);
    std::optional<std::span<const BlockID>>
    request_blocks(const scheduler::Request &request) const;
    std::optional<std::span<BlockID>>
    request_blocks(const scheduler::Request &request);
    size_t num_free_blocks() const noexcept { return _free_blocks.size(); }
    size_t num_total_blocks() const noexcept { return _storage.num_blocks(); }
    KVCacheStorage &storage() noexcept { return _storage; }
    const KVCacheStorage &storage() const noexcept { return _storage; }
    const KVCacheSpec &spec() const noexcept { return _spec; }
    size_t allocated_bytes() const {
        return _spec.bytes_total(_storage.num_blocks());
    }
    size_t max_cache_tokens() const {
        return (num_total_blocks() - 1) * _spec.tokens_per_block;
    }

  private:
    KVCacheStorage _storage;
    // physical block metadata
    std::vector<KVCacheBlock> _blocks;
    // hashing -> block id map
    std::unordered_map<size_t, BlockID> _cached_blocks;
    std::deque<BlockID> _free_blocks;
    // virtual block map
    std::unordered_map<scheduler::RequestID, std::vector<BlockID>> _requests;
    KVCacheSpec _spec;

    // block in cache, maybe in free list, retain block
    void retain_block(BlockID id);
    // free request, ref-=1, if ref=0, move to free list, but stay in cache
    void release_block(BlockID id);
    // computed block, insert into cache
    void cache_block(BlockID id, size_t hash);
    // block re-allocated in freelist, remove from cache, reset block
    void reset_block(BlockID id);
};

size_t calculate_kv_budget(engine::EngineSpec engine_spec,
                           compute::MemoryInfo backend_memory_info);

std::span<const TokenID> get_block_token_ids(const scheduler::Request &request,
                                             size_t block_id,
                                             size_t num_tokens_per_block);

} // namespace kv_cache
