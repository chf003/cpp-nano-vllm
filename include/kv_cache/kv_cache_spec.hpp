#pragma once
#include "compute/dtype.hpp"
#include "compute/tensor.hpp"
#include <array>
#include <cstddef>
#include <stdexcept>
#include <sys/types.h>

namespace YAML {
class Node;
}

namespace kv_cache {

// necessary configs to derive
struct KVCacheSpec {
    size_t num_layers = 0;
    size_t tokens_per_block = 0;
    size_t num_kv_heads = 0;
    size_t head_dim = 0;
    compute::DType dtype = compute::DType::Float32;

  public:
    size_t bytes_per_layer_block() const {
        return compute::checked_mul(
            std::array<size_t, 5>{size_t{2}, tokens_per_block, num_kv_heads,
                                  head_dim, compute::dtype_bytes(dtype)});
    }
    size_t bytes_per_global_block() const {
        return compute::checked_mul(
            std::array<size_t, 2>{num_layers, bytes_per_layer_block()});
    }
    size_t bytes_total(size_t num_blocks) const {
        return compute::checked_mul(
            std::array<size_t, 2>{num_blocks, bytes_per_global_block()});
    }
    static KVCacheSpec from_yaml(const YAML::Node &node);

    void validate() {
        if (num_layers == 0) {
            throw std::invalid_argument("Model must have at least 1 layer");
        }
        if (tokens_per_block == 0) {
            throw std::invalid_argument("block must contain at least 1 token");
        }
        if (num_kv_heads == 0) {
            throw std::invalid_argument("model must have at least 1 kv head");
        }
        if (head_dim == 0) {
            throw std::invalid_argument(
                "token embeddings must have dimnesion >1");
        }
    }
};

} // namespace kv_cache
