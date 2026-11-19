#include "compute/metal_backend.hpp"
#include "compute/backend.hpp"
#include "compute/backend_spec.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Foundation/NSString.hpp>
#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/MTLComputePipeline.hpp>
#include <Metal/MTLDevice.hpp>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace compute {
/** MetalBuffer Implementation */
MetalBuffer::MetalBuffer(size_t byte_size, MTL::Device &device)
    : _size_bytes(byte_size) {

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

void MetalBuffer::upload(std::span<const std::byte> src, size_t byte_offset) {
    // confirm size match
    if (byte_offset > this->size_bytes() ||
        src.size_bytes() > this->size_bytes() - byte_offset) {
        throw std::invalid_argument("Upload size exceed buffer boundary");
    }
    // Validate offset and length first.
    if (src.empty()) {
        return;
    }

    std::byte *data = static_cast<std::byte *>(this->_buffer->contents());
    // memcp to buffer
    std::memcpy(data + byte_offset, src.data(), src.size_bytes());
}

void MetalBuffer::download(std::span<std::byte> dst, size_t byte_offset) const {
    // confirm size match
    if (byte_offset > this->size_bytes() ||
        dst.size_bytes() > this->size_bytes() - byte_offset) {
        throw std::invalid_argument("Download size exceed buffer boundary");
    }
    if (dst.empty()) {
        return;
    }

    std::byte *data = static_cast<std::byte *>(this->_buffer->contents());
    std::memcpy(dst.data(), data + byte_offset, dst.size_bytes());
}

std::span<const std::byte> MetalBuffer::as_span(size_t byte_offset,
                                                size_t length) const {
    // confirm byte offset, length valid
    if (byte_offset > size_bytes() || length > size_bytes() - byte_offset) {
        throw std::out_of_range("Span range out of buffer boundary");
    }
    void *raw = _buffer.get()->contents();
    std::span<const std::byte> bytes =
        std::span{static_cast<std::byte *>(raw), size_bytes()};
    return bytes.subspan(byte_offset, length);
}
std::span<std::byte> MetalBuffer::as_span(size_t byte_offset, size_t length) {
    // confirm byte offset, length valid
    if (byte_offset > size_bytes() || length > size_bytes() - byte_offset) {
        throw std::out_of_range("Span range out of buffer boundary");
    }
    void *raw = _buffer.get()->contents();
    std::span<std::byte> bytes =
        std::span{static_cast<std::byte *>(raw), size_bytes()};
    return bytes.subspan(byte_offset, length);
}

/** MetalSession Implementation */
MetalSession::MetalSession(MetalBackend &backend)
    : _queue(NS::TransferPtr(backend.device().newCommandQueue())),
      _backend(backend) {}

void MetalSession::synchronize() {
    if (!this->_last_cmd) {
        return;
    }
    this->_last_cmd->waitUntilCompleted();
    if (this->_last_cmd->status() != MTL::CommandBufferStatusCompleted)
        throw std::runtime_error("Metal execution failed");
    _last_cmd.reset();
}

void MetalSession::track_command(std::string name, MTL::CommandBuffer *cmd) {
    auto retained_cmd = NS::RetainPtr(cmd);
    _last_cmd = retained_cmd;

    // add to pending list
    this->_pending_kernels.push_back(
        PendingMetalKernel{std::move(name), std::move(retained_cmd)});
}

std::vector<KernelTiming> MetalSession::collect_kernel_timing() {
    // suppose session.synchronize called explicitly
    std::vector<KernelTiming> kernel_timings;
    kernel_timings.reserve(this->_pending_kernels.size());

    for (const auto &record : this->_pending_kernels) {
        if (record.cmd->status() != MTL::CommandBufferStatusCompleted) {
            throw std::runtime_error("Metal execution not completed");
        }
        double elapsed_time =
            (record.cmd->GPUEndTime() - record.cmd->GPUStartTime()) * 1000.0;
        kernel_timings.push_back(KernelTiming{record.name, elapsed_time});
    }
    return kernel_timings;
}

/** MetalBackend Implementation */
MetalBackend::MetalBackend(BackendSpec backend_spec) : Backend(backend_spec) {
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
    if (backend_spec.metallib_path == std::nullopt) {
        throw std::invalid_argument("Metal Lib path must be set, or use "
                                    "default through backend factory");
    }
    auto metal_path = backend_spec.metallib_path.value().string();
    this->_library = NS::TransferPtr(this->_device->newLibrary(
        NS::String::string(metal_path.c_str(), NS::UTF8StringEncoding),
        &error));
    if (!this->_library) {
        throw std::runtime_error("Library load failed" + metal_path);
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

std::unique_ptr<Buffer> MetalBackend::allocate(size_t byte_size) {
    return std::make_unique<MetalBuffer>(byte_size, *this->_device.get());
}
std::unique_ptr<Session> MetalBackend::create_session() {
    return std::make_unique<MetalSession>(*this);
}
MemoryInfo MetalBackend::memory_info() const {
    // TODO: min(config, _device_max)
    size_t max_buffer_bytes = std::min(size_t{_device->maxBufferLength()},
                                       _backend_spec.max_buffer_bytes);
    size_t recommended_working_size_bytes =
        std::min(size_t{_device->recommendedMaxWorkingSetSize()},
                 _backend_spec.recommended_working_size_bytes);
    size_t current_allocated_bytes = _device->currentAllocatedSize();
    return MemoryInfo{max_buffer_bytes, current_allocated_bytes,
                      recommended_working_size_bytes};
}

} // namespace compute
