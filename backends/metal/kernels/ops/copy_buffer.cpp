#include "copy_buffer.hpp"
#include <Foundation/NSTypes.hpp>
#include <Metal/MTLBlitCommandEncoder.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>

namespace kernels {
void copyBuffer(compute::MetalOpContext &ctx, BufferView src, BufferView dst,
                size_t size_bytes) {
    auto *cmd = ctx.command_buffer();
    NS::UInteger size_bytes_uint = static_cast<NS::UInteger>(size_bytes);
    NS::UInteger src_offset_uint = static_cast<NS::UInteger>(src.byte_offset);
    NS::UInteger dst_offset_uint = static_cast<NS::UInteger>(dst.byte_offset);

    MTL::BlitCommandEncoder *blitEncoder = cmd->blitCommandEncoder();
    blitEncoder->copyFromBuffer(src.buffer, src_offset_uint, dst.buffer,
                                dst_offset_uint, size_bytes_uint);
    blitEncoder->endEncoding();
    // caller to submit
}

} // namespace kernels
