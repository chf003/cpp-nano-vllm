#include "kv_cache/kv_cache.hpp"
#include "compute/backend.hpp"
#include "compute/tensor.hpp"
#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "scheduler/request.hpp"
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace kv_cache {

/**  KV Cache Storage */
KVCacheStorage::KVCacheStorage(KVCacheSpec spec, compute::Backend &backend,
                               size_t num_blocks)
    : _num_blocks(num_blocks), _spec(spec) {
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

    auto r = std::ranges::views::iota(size_t{1}, num_blocks);
    // initial free blocks: [1, n-1]
    // blockID 0 is reserved for padding
    _free_blocks = std::deque<BlockID>(r.begin(), r.end());
    _requests =
        std::unordered_map<scheduler::RequestID, std::vector<BlockID>>();
    _cached_blocks = std::unordered_map<size_t, BlockID>();
    _blocks.resize(num_blocks);
    for (size_t i = 0; i < num_blocks; i++) {
        _blocks[i].block_id = i;
    }
}

std::optional<std::span<const BlockID>>
KVCacheManager::request_blocks(const scheduler::Request &request) const {
    auto it = _requests.find(request.request_id);
    if (it == _requests.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<std::span<BlockID>>
KVCacheManager::request_blocks(const scheduler::Request &request) {
    auto it = _requests.find(request.request_id);
    if (it == _requests.end()) {
        return std::nullopt;
    }
    return it->second;
}

/** Reuse prefix blocks */
size_t KVCacheManager::reuse_cached_blocks(const scheduler::Request &request) {
    // suppose new requests
    {
        auto it = _requests.find(request.request_id);
        if (it != _requests.end() || request.num_computed_tokens != 0) {
            throw std::invalid_argument("Must be a new request");
        }
    }

    size_t tokens_per_block = _spec.tokens_per_block;
    std::vector<BlockID> cached_blocks = std::vector<BlockID>();
    std::span<const TokenID> tokens = std::span{request.token_ids};
    size_t prev = FNV_OFFSET;
    for (size_t i = 0;
         i < tokens.size() && (i + tokens_per_block) < tokens.size();
         i += tokens_per_block) {
        // block: i:i+tokens_per_block
        std::span<const TokenID> block_tokens =
            tokens.subspan(i, tokens_per_block);
        // compute block hash
        size_t hash = hash_block(block_tokens, prev);
        // check if hash in cached block map
        auto it = _cached_blocks.find(hash);
        if (it == _cached_blocks.end()) {
            break;
        }

        cached_blocks.push_back(it->second);

        retain_block(it->second);

        prev = hash;
    }

    // add request to map
    _requests.insert({request.request_id, cached_blocks});
    return cached_blocks.size() * tokens_per_block;
}
bool KVCacheManager::reserve(const scheduler::Request &request,
                             size_t num_target_tokens) {
    /** Usage:
     *  Scheduler request num_target_tokens (including already computed)
     *  reserve check if new blocks required
     */
    // ceiling division
    size_t required_blocks = num_target_tokens / _spec.tokens_per_block +
                             (num_target_tokens % _spec.tokens_per_block != 0);

    // get already reserved blocks
    auto it = _requests.find(request.request_id);
    const size_t current_allocated_blocks =
        (it == _requests.end()) ? 0 : it->second.size();

    if (required_blocks <= current_allocated_blocks) {
        return true;
    }
    const size_t new_blocks = required_blocks - current_allocated_blocks;
    if (_free_blocks.size() < new_blocks) {
        return false;
    }

    std::vector<BlockID> &blocks =
        _requests.try_emplace(request.request_id).first->second;
    blocks.resize(required_blocks);

    for (size_t i = current_allocated_blocks; i < required_blocks; i++) {
        blocks[i] = _free_blocks.front();
        _free_blocks.pop_front();

        reset_block(blocks[i]);

        _blocks[blocks[i]].ref_count += 1;
    }

    return true;
}
void KVCacheManager::cache_computed_blocks(const scheduler::Request &request) {
    // suppose request num_computed_tokens already updated by caller
    // suppose actual KV slot already written to GPU by kernel
    size_t num_cachable_blocks =
        request.num_computed_tokens / _spec.tokens_per_block;
    std::optional<std::span<BlockID>> blocks = request_blocks(request);
    if (blocks == std::nullopt) {
        throw std::invalid_argument(
            "Request not exists, call reuse_cached_blocks first");
    }
    size_t prev = FNV_OFFSET;
    // TODO use binary search to locate uncached blocks
    for (size_t i = 0; i < num_cachable_blocks; i++) {
        BlockID physical_block_id = blocks.value()[i];

        if (_blocks[physical_block_id].block_hash == std::nullopt) {
            // compute hash
            size_t hash = hash_block(
                get_block_token_ids(request, i, _spec.tokens_per_block), prev);

            // check if new hash already in cache
            auto it = _cached_blocks.find(hash);
            if (it != _cached_blocks.end()) {
                // replace the block to cache with existing cached block
                BlockID cached_id = it->second;
                retain_block(cached_id);
                blocks.value()[i] = cached_id;

                release_block(physical_block_id);
                physical_block_id = cached_id;
            } else {
                cache_block(physical_block_id, hash);
            }
        }
        // else, already cached block
        prev = _blocks[physical_block_id].block_hash.value();
    }
}
void KVCacheManager::free_request(const scheduler::Request &request) {
    // if request not in map, return
    auto it = _requests.find(request.request_id);
    if (it == _requests.end()) {
        return;
    }

    for (BlockID &block_id : it->second) {
        release_block(block_id);
    }
    _requests.erase(it);
}

/** private block helpers */
void KVCacheManager::retain_block(BlockID id) {
    // the block exists in cache, maybe in free list
    // hash hit by new request, move the block out of free list if exists
    // ref_count += 1
    // used by reuse_cached_blocks

    if (_blocks[id].ref_count == 0) {
        // block in free list, remove from free list
        std::erase(_free_blocks, id);
    }
    _blocks[id].ref_count += 1;
}
void KVCacheManager::release_block(BlockID id) {
    // called when request released
    // suppose ref count always > 0
    if (_blocks[id].ref_count == 0) {
        throw std::runtime_error("Block to release must have ref_count>0");
    }
    _blocks[id].ref_count -= 1;
    // ref count = 0 block can also be reused
    // move to free list, when block pop from free list, reset block
    if (_blocks[id].ref_count == 0) {
        _free_blocks.push_back(id);
    }
}
void KVCacheManager::reset_block(BlockID id) {
    // block in both free list and cache
    // block re-allocated, need to remove from cache
    if (_blocks[id].ref_count != 0) {
        throw std::runtime_error("Block to reset must have ref_count=0");
    }

    std::optional<size_t> hash = _blocks[id].block_hash;
    if (hash.has_value()) {
        // exists also in cache, needs cleanup
        auto it = _cached_blocks.find(hash.value());
        if (it != _cached_blocks.end() && it->second == id) {
            // hash exists in cache
            _cached_blocks.erase(hash.value());
        }
    }

    _blocks[id].reset();
}
void KVCacheManager::cache_block(BlockID id, size_t hash) {
    // block already assigned to a request, but not filled yet
    // new filled blocks needs to compute hash, and save to cache
    if (_blocks[id].ref_count == 0) {
        throw std::runtime_error("Block to cache must have ref_count>0");
    }
    if (_blocks[id].block_hash.has_value()) {
        if (_blocks[id].block_hash.value() != hash) {
            throw std::runtime_error("Block already has a different hash");
        }
        return;
    }
    _blocks[id].block_hash = hash;
    _cached_blocks.insert({hash, id});
}

std::span<const TokenID> get_block_token_ids(const scheduler::Request &request,
                                             size_t block_id,
                                             size_t num_tokens_per_block) {
    size_t begin = num_tokens_per_block * block_id;
    return std::span{request.token_ids}.subspan(begin, num_tokens_per_block);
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

    // TODO: remove model size bytes, model size might overflow
    // Suppose model will be allocated in gpu first, before allocating kv cache
    size_t budget =
        static_cast<double>(engine_spec.kv_cache_memory_utilization) *
        (recommended_working_size_bytes - allocated_bytes - model_size_bytes);

    return budget;
}

size_t hash_token_id(const TokenID token_id, size_t prev) {
    size_t hash = prev;
    // hash 4 bytes
    for (int i = 0; i < 4; i++) {
        std::uint8_t byte = static_cast<std::uint8_t>(token_id >> (i * 8));
        hash ^= byte;
        hash *= FNV_PRIME;
    }
    return hash;
}

size_t hash_block(std::span<const TokenID> block_token_ids, size_t prev) {
    size_t hash = prev;
    for (const TokenID &token_id : block_token_ids) {
        hash = hash_token_id(token_id, hash);
    }
    return hash;
}

} // namespace kv_cache
