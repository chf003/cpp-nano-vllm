#pragma once
#include "compute/backend.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include <cstddef>
#include <deque>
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

    size_t num_blocks() const noexcept { return _num_blocks; }
    const KVCacheSpec &spec() const noexcept { return _spec; }
    size_t allocated_bytes() const { return _spec.bytes_total(_num_blocks); }

  private:
    // [num_blocks, 2, block_tokens, kv_heads, head_dim] per layer
    // 0 = key, 1 = value
    std::vector<compute::Tensor> _layers;
    KVCacheSpec _spec;
    size_t _num_blocks;
};

class KVCacheManager {

  private:
    std::deque<size_t> _free_blocks;
};

} // namespace kv_cache
