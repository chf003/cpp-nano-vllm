#include "compute/metal_backend.hpp"
#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_kernels.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Foundation/NSString.hpp>
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/MTLDevice.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

namespace compute {
/** MetalBuffer Implementation */
MetalBuffer::MetalBuffer(DType dtype, size_t size, MTL::Device &device)
    : Buffer(dtype, size) {

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    // max allocatable buffr size
    size_t max_buffer_size = device.maxBufferLength();
    if (this->size_bytes() > max_buffer_size) {
        throw std::invalid_argument("Invalid Buffer length");
    }

    this->_buffer = NS::TransferPtr(
        device.newBuffer(this->size_bytes(), MTL::ResourceStorageModeShared));

    if (!_buffer) {
        throw std::runtime_error("Metal buffer allocation failed");
    }
}

void MetalBuffer::upload(std::span<const std::byte> src) {
    // confirm size match
    if (src.size_bytes() != this->size_bytes()) {
        throw std::invalid_argument("Upload size mismatch");
    }

    // memcp to buffer
    std::memcpy(this->_buffer->contents(), src.data(), this->size_bytes());
}

void MetalBuffer::download(std::span<std::byte> dst) const {
    // confirm size match
    if (dst.size_bytes() != this->size_bytes()) {
        throw std::invalid_argument("Download size mismatch");
    }
    std::memcpy(dst.data(), this->_buffer->contents(), this->size_bytes());
}

const MetalBuffer &MetalBuffer::as_metalbuffer(const Buffer &buffer) {
    const auto *ptr = dynamic_cast<const MetalBuffer *>(&buffer);
    if (!ptr) {
        throw std::invalid_argument("Expected Metal Buffer");
    }
    return *ptr;
}
MetalBuffer &MetalBuffer::as_metalbuffer(Buffer &buffer) {
    auto *ptr = dynamic_cast<MetalBuffer *>(&buffer);
    if (!ptr) {
        throw std::invalid_argument("Expected CPU Buffer");
    }
    return *ptr;
}

/** MetalSession Implementation */
MetalSession::MetalSession(MetalBackend &backend)
    : _queue(NS::TransferPtr(backend.device().newCommandQueue())),
      _backend(backend) {}

void MetalSession::add(const Buffer &a, const Buffer &b, Buffer &out,
                       size_t N) {
    // confirm length match
    // check dtype match
    if (a.dtype() != b.dtype()) {
        throw std::invalid_argument("Mismatched DType");
    }

    if (a.size() != b.size() || a.size() != out.size() || a.size() != N) {
        throw std::invalid_argument("Mismatched length");
    }

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    MTL::CommandBuffer *cmd = this->_queue->commandBuffer();
    MTL::ComputeCommandEncoder *encoder = cmd->computeCommandEncoder();

    auto &pipeline =
        this->_backend.get_pipeline(metal_kernel_router(a.dtype(), "add_vec"));
    encoder->setComputePipelineState(&pipeline);

    encoder->setBuffer(&MetalBuffer::as_metalbuffer(a).data(), 0, 0);
    encoder->setBuffer(&MetalBuffer::as_metalbuffer(b).data(), 0, 1);
    encoder->setBuffer(&MetalBuffer::as_metalbuffer(out).data(), 0, 2);

    const auto length = N;
    if (length > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("array size out of limit");
    }
    const auto length_u32 = static_cast<std::uint32_t>(length);
    encoder->setBytes(&length_u32, sizeof(uint32_t), 3);

    // 256 threads per block by default
    const auto threadsPerBlock =
        std::min<NS::UInteger>(256, pipeline.maxTotalThreadsPerThreadgroup());
    // block number
    const auto blockDim = (length_u32 + threadsPerBlock - 1) / threadsPerBlock;

    encoder->dispatchThreadgroups(MTL::Size(blockDim, 1, 1),
                                  MTL::Size(threadsPerBlock, 1, 1));
    encoder->endEncoding();
    // Keep the command buffer alive after the pool exits
    _last_cmd = NS::RetainPtr(cmd);

    cmd->commit();
}

void MetalSession::synchronize() {
    if (!this->_last_cmd) {
        return;
    }
    this->_last_cmd->waitUntilCompleted();
    if (this->_last_cmd->status() != MTL::CommandBufferStatusCompleted)
        throw std::runtime_error("Metal execution failed");
    _last_cmd.reset();
}

/** MetalBackend Implementation */
MetalBackend::MetalBackend(const std::filesystem::path &metal_path) {
    // TODO: pass in device configs
    // TODO: add logging info, e.g. initialized device
    // device->name()->utf8String()

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    this->_device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!this->_device) {
        throw std::runtime_error("No available metal device");
    }

    NS::Error *error = nullptr;

    // init library
    auto path = metal_path.string();
    this->_library = NS::TransferPtr(this->_device->newLibrary(
        NS::String::string(metal_path.c_str(), NS::UTF8StringEncoding),
        &error));
    if (!this->_library) {
        throw std::runtime_error("Library load failed" + path);
    }

    // init pipeline map
    this->_pipeline_map = {};
}

/** lazy load metal kernel
 * If already in pipeline map, get and return
 * If not, load kernel function, get pipeline, save to map, return
 */
MTL::ComputePipelineState &MetalBackend::get_pipeline(const std::string key) {
    // std::string key{kernel_name};
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    auto it = this->_pipeline_map.find(key);
    if (it != this->_pipeline_map.end()) {
        // already in map, return directly
        return *it->second.get();
    }

    NS::Error *error = nullptr;

    // not exists in map, load function
    auto function = NS::TransferPtr(this->_library->newFunction(
        NS::String::string(key.c_str(), NS::UTF8StringEncoding)));
    if (!function) {
        throw std::runtime_error("Kernel not found: " + key);
    }

    // get pipeline
    auto pipeline = NS::TransferPtr(
        this->_device->newComputePipelineState(function.get(), &error));
    if (!pipeline) {
        throw std::runtime_error("Pipeline creation failed: " + key);
    }

    // add to map
    auto [index, inserted] =
        this->_pipeline_map.emplace(std::move(key), std::move(pipeline));

    return *index->second.get();
}

std::unique_ptr<Buffer> MetalBackend::allocate(DType dtype, size_t size) {
    return std::make_unique<MetalBuffer>(dtype, size, *this->_device.get());
}
std::unique_ptr<Session> MetalBackend::create_session() {
    return std::make_unique<MetalSession>(*this);
}

} // namespace compute
