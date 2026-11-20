#pragma once
#include "compute/backend.hpp"
#include "engine/engine_spec.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "scheduler/Request.hpp"
#include <cstddef>
#include <deque>
#include <optional>
#include <unordered_map>
#include <vector>

namespace kv_cache {

class KVCacheStorage {
  public:
    explicit KVCacheStorage(KVCacheSpec &spec, compute::Backend &backend,
                            size_t num_blocks);
    compute::Tensor get_block(size_t layer_id, size_t block_id) const;
    compute::Tensor get_key_block(size_t layer_id, size_t block_id) const;
    compute::Tensor get_value_block(size_t layer_id, size_t block_id) const;
    compute::Tensor get_layer(size_t layer_id) const;

    size_t num_blocks() const noexcept { return _num_blocks; }

  private:
    // [num_blocks, 2, block_tokens, kv_heads, head_dim] per layer
    // 0 = key, 1 = value
    std::vector<compute::Tensor> _layers;
    size_t _num_blocks;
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

    bool reserve(const scheduler::RequestID &request_id,
                 size_t num_total_tokens);
    void free_request(const scheduler::RequestID &request_id);
    std::optional<const std::vector<size_t> *>
    request_blocks(const scheduler::RequestID &request_id) const;
    size_t num_free_blocks() const noexcept { return _free_blocks.size(); }
    size_t num_total_blocks() const noexcept { return _storage.num_blocks(); }
    KVCacheStorage &storage() noexcept { return _storage; }
    const KVCacheStorage &storage() const noexcept { return _storage; }
    const KVCacheSpec &spec() const noexcept { return _spec; }
    size_t allocated_bytes() const {
        return _spec.bytes_total(_storage.num_blocks());
    }

  private:
    KVCacheStorage _storage;
    std::deque<size_t> _free_blocks;
    std::unordered_map<scheduler::RequestID, std::vector<size_t>> _requests;
    KVCacheSpec _spec;
};

size_t calculate_kv_budget(engine::EngineSpec engine_spec,
                           compute::MemoryInfo backend_memory_info);

} // namespace kv_cache
