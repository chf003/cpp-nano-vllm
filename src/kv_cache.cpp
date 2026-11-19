#include "kv_cache/kv_cache.hpp"
#include "compute/tensor.hpp"
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace kv_cache {

KVCacheStorage::KVCacheStorage(KVCacheSpec spec, compute::Backend &backend,
                               size_t num_blocks)
    : _spec(spec), _num_blocks(num_blocks) {
    // bytes boundary would be validaed in buffer initialization
    _layers.reserve(spec.num_layers);
    for (size_t i = 0; i < spec.num_layers; i++) {
        _layers.push_back(
            compute::Tensor::empty(backend,
                                   {num_blocks, 2, spec.tokens_per_block,
                                    spec.num_kv_heads, spec.head_dim},
                                   spec.dtype));
    }
}

compute::Tensor KVCacheStorage::get_block(size_t layer_id,
                                          size_t block_id) const {
    // block id will be checked in tensor select method
    return _layers.at(layer_id).select(0, block_id);
}

compute::Tensor KVCacheStorage::get_key_block(size_t layer_id,
                                              size_t block_id) const {
    return get_block(layer_id, block_id).select(0, 0);
}

compute::Tensor KVCacheStorage::get_value_block(size_t layer_id,
                                                size_t block_id) const {
    return get_block(layer_id, block_id).select(0, 1);
}

compute::Tensor KVCacheStorage::get_layer(size_t layer_id) const {
    // vector.at returns reference, casting to class creates a copy
    return _layers.at(layer_id);
}

} // namespace kv_cache
