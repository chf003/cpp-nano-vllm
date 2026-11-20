#include "kv_cache/kv_cache.hpp"
#include "compute/backend.hpp"
#include "compute/tensor.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "scheduler/Request.hpp"
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <deque>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace kv_cache {

/**  KV Cache Storage */
KVCacheStorage::KVCacheStorage(KVCacheSpec &spec, compute::Backend &backend,
                               size_t num_blocks)
    : _num_blocks(num_blocks) {
    // bytes boundary would be validaed in buffer initialization
    if (spec.num_layers == 0) {
        throw std::invalid_argument("Must have at least 1 layer");
    }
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

/** KV Cache Manager */
KVCacheManager::KVCacheManager(KVCacheSpec spec, compute::Backend &backend,
                               size_t num_blocks)
    : _storage(KVCacheStorage(spec, backend, num_blocks)), _spec(spec) {

    auto r = std::ranges::views::iota(size_t{0}, num_blocks);
    // initial free blocks: [0, n-1]
    _free_blocks = std::deque<size_t>(r.begin(), r.end());
    _requests = std::unordered_map<scheduler::RequestID, std::vector<size_t>>();
}
std::optional<const std::vector<size_t> *>
KVCacheManager::request_blocks(const scheduler::RequestID &request_id) const {
    auto it = _requests.find(request_id);
    if (it == _requests.end()) {
        return std::nullopt;
    }
    return &it->second;
}

bool KVCacheManager::reserve(const scheduler::RequestID &request_id,
                             size_t num_total_tokens) {
    // ceiling division
    size_t required_blocks = num_total_tokens / _spec.tokens_per_block +
                             (num_total_tokens % _spec.tokens_per_block != 0);

    // get already reserved blocks
    auto it = _requests.find(request_id);
    const size_t current_allocated_blocks =
        (it == _requests.end()) ? 0 : it->second.size();

    if (required_blocks < current_allocated_blocks) {
        return true;
    }
    const size_t new_blocks = required_blocks - current_allocated_blocks;
    if (_free_blocks.size() < new_blocks) {
        return false;
    }

    std::vector<size_t> &blocks =
        _requests.try_emplace(request_id).first->second;
    blocks.resize(required_blocks);

    for (size_t i = current_allocated_blocks; i < required_blocks; i++) {
        blocks[i] = _free_blocks.front();
        _free_blocks.pop_front();
    }

    return true;

} // namespace kv_cache

void KVCacheManager::free_request(const scheduler::RequestID &request_id) {
    // if request_id not in map, return
    auto it = _requests.find(request_id);
    if (it == _requests.end()) {
        return;
    }
    _free_blocks.insert(_free_blocks.end(), it->second.begin(),
                        it->second.end());
    _requests.erase(it);
}

size_t calculate_kv_budget(engine::EngineSpec engine_spec,
                           compute::MemoryInfo backend_memory_info) {
    // budget = kv_utilization * (working_space - allocated_bytes - model_size)
    size_t recommended_working_size_bytes =
        backend_memory_info.recommended_working_set_bytes;
    size_t allocated_bytes =
        (backend_memory_info.current_allocated_bytes == std::nullopt)
            ? size_t{0}
            : backend_memory_info.current_allocated_bytes.value();
    // TODO: replace with model paramaters size speculation
    size_t model_size_bytes = engine_spec.model_spec.model_weight_bytes;

    if (allocated_bytes > recommended_working_size_bytes) {
        throw std::overflow_error("No free GPU memory");
    }

    // TODO: remove model size bytes
    // Suppose model will be allocated in gpu first, before allocating kv cache
    size_t budget =
        static_cast<double>(engine_spec.kv_cache_memory_utilization) *
        (recommended_working_size_bytes - allocated_bytes - model_size_bytes);

    return budget;
}

} // namespace kv_cache
