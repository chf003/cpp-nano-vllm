#include "copy_buffer.hpp"
#include <Foundation/NSTypes.hpp>
#include <Metal/MTLBlitCommandEncoder.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>

namespace kernels {
void copyBuffer(compute::MetalOpContext &ctx, const MTL::Buffer *src,
                MTL::Buffer *dst, uint32_t size_bytes, uint32_t src_offset,
                uint32_t dst_offset) {
    auto *cmd = ctx.command_buffer();
    NS::UInteger size_bytes_uint = static_cast<NS::UInteger>(size_bytes);
    NS::UInteger src_offset_uint = static_cast<NS::UInteger>(src_offset);
    NS::UInteger dst_offset_uint = static_cast<NS::UInteger>(dst_offset);

    MTL::BlitCommandEncoder *blitEncoder = cmd->blitCommandEncoder();
    blitEncoder->copyFromBuffer(src, src_offset_uint, dst, dst_offset_uint,
                                size_bytes_uint);
    blitEncoder->endEncoding();
    // caller to submit
}

} // namespace kernels
