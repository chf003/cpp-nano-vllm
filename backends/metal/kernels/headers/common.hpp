#pragma once

#include <Metal/MTLBuffer.hpp>
#include <cstddef>
namespace kernels {

// TODO: Non-continuous tensors should be handled in session layer
// read-only
// non-continuous tensor -> copy to continuous tensor -> passin to op layer
// write-access
// non-continuous tensor -> create continuous tensor ->
// op layer write to continuous memory ->
// session layer write results back to original non-continuous memory

struct BufferView {
    // Non-owning view into a contiguous region of the allocation.
    MTL::Buffer *buffer;
    size_t byte_offset = 0;

    BufferView(MTL::Buffer *buffer, size_t byte_offset)
        : buffer(buffer), byte_offset(byte_offset) {}

    // Keep implicit conversion from a whole buffer at offset zero.
    BufferView(MTL::Buffer *buffer) : BufferView(buffer, 0) {}
};

} // namespace kernels
