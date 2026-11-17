
#include "compute/dtype.hpp"
#include <cstddef>
#include <sys/types.h>
namespace kv_cache {

// necessary configs to derive
struct KVCacheSpec {
    uint layers;
    uint tokens_per_block;
    uint kv_heads;
    uint head_dim;
    compute::DType dtype;
};

} // namespace kv_cache
