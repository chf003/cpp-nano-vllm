#pragma once
#include "compute/dtype.hpp"
#include "compute/tensor.hpp"
#include <array>
#include <cstddef>
#include <sys/types.h>

namespace YAML {
class Node;
}

namespace kv_cache {

// necessary configs to derive
struct KVCacheSpec {
    size_t num_layers;
    size_t tokens_per_block;
    size_t num_kv_heads;
    size_t head_dim;
    compute::DType dtype;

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
};

} // namespace kv_cache
