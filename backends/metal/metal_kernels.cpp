#include "compute/metal_kernels.hpp"
#include "compute/backend.hpp"
#include "compute/metal_backend.hpp"
#include "compute/tensor.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>

namespace compute {

void MetalSession::add(const Tensor &a, const Tensor &b, Tensor &out) {
    if (a.backend() != BackendKind::Metal ||
        b.backend() != BackendKind::Metal ||
        out.backend() != BackendKind::Metal) {
        throw std::invalid_argument("Addition requires Metal tensors");
    }
    // check dtype match
    if (a.dtype() != b.dtype() || a.dtype() != out.dtype()) {
        throw std::invalid_argument("Mismatched DType");
    }

    if (a.shape() != b.shape() || a.shape() != out.shape()) {
        throw std::invalid_argument("Mismatched shape");
    }
    if (!a.is_continuous() || !b.is_continuous() || !out.is_continuous()) {
        throw std::invalid_argument("Addition requires continuous tensors");
    }
    const auto length = a.numel();
    // if (length > std::numeric_limits<std::uint64_t>::max()) {
    //     throw std::overflow_error("array size out of limit: u64");
    // }

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    MTL::CommandBuffer *cmd = this->_queue->commandBuffer();
    MTL::ComputeCommandEncoder *encoder = cmd->computeCommandEncoder();

    std::string kernel_name = metal_kernel_router(a.dtype(), "add_vec");
    auto &pipeline = this->_backend.get_pipeline(kernel_name);
    encoder->setComputePipelineState(&pipeline);

    encoder->setBuffer(&cast_as_subclass<Buffer, MetalBuffer>(a.data()).data(),
                       a.byte_offset(), 0);
    encoder->setBuffer(&cast_as_subclass<Buffer, MetalBuffer>(b.data()).data(),
                       b.byte_offset(), 1);
    encoder->setBuffer(
        &cast_as_subclass<Buffer, MetalBuffer>(out.data()).data(),
        out.byte_offset(), 2);

    const auto length_u64 = static_cast<std::uint64_t>(length);
    encoder->setBytes(&length_u64, sizeof(uint64_t), 3);

    // 256 threads per block by default
    const auto threadsPerBlock =
        std::min<NS::UInteger>(256, pipeline.maxTotalThreadsPerThreadgroup());
    // block number
    const auto blockDim = (length_u64 + threadsPerBlock - 1) / threadsPerBlock;

    encoder->dispatchThreadgroups(MTL::Size(blockDim, 1, 1),
                                  MTL::Size(threadsPerBlock, 1, 1));
    encoder->endEncoding();
    // Keep the command buffer alive after the pool exits
    cmd->commit();
    this->track_command(kernel_name, cmd);
}

} // namespace compute
