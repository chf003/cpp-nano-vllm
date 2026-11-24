#include "compute/cpu_backend.hpp"
#include "compute/backend.hpp"
#include "compute/backend_spec.hpp"
#include "compute/cpu_kernels.hpp"
#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace compute {

CPUBuffer::CPUBuffer(size_t byte_size) : _size_bytes(byte_size) {
    // TODO: confirm the bytes within device limit
    this->_buffer = std::make_unique<std::byte[]>(this->size_bytes());
}
std::span<const std::byte> CPUBuffer::as_span(size_t byte_offset,
                                              size_t length) const {
    // confirm byte offset, length valid
    if (byte_offset > size_bytes() || length > size_bytes() - byte_offset) {
        throw std::out_of_range("Span range out of buffer boundary");
    }
    std::span<const std::byte> bytes =
        std::span{_buffer.get(), this->size_bytes()};
    return bytes.subspan(byte_offset, length);
}
std::span<std::byte> CPUBuffer::as_span(size_t byte_offset, size_t length) {
    // confirm byte offset, length valid
    if (byte_offset > size_bytes() || length > size_bytes() - byte_offset) {
        throw std::out_of_range("Span range out of buffer boundary");
    }
    std::span<std::byte> bytes = std::span{_buffer.get(), this->size_bytes()};
    return bytes.subspan(byte_offset, length);
}

void CPUBuffer::upload(std::span<const std::byte> src, size_t byte_offset) {
    if (byte_offset > this->size_bytes() ||
        src.size_bytes() > this->size_bytes() - byte_offset) {
        throw std::invalid_argument("Upload size exceed buffer boundary");
    }

    // Validate offset and length first.
    if (src.empty()) {
        return;
    }

    std::memcpy(this->_buffer.get() + byte_offset, src.data(),
                src.size_bytes());
}
void CPUBuffer::download(std::span<std::byte> dst, size_t byte_offset) const {
    if (byte_offset > this->size_bytes() ||
        dst.size_bytes() > this->size_bytes() - byte_offset) {
        throw std::invalid_argument("Download size exceed buffer boundary");
    }
    if (dst.empty()) {
        return;
    }
    std::memcpy(dst.data(), this->_buffer.get() + byte_offset,
                dst.size_bytes());
}

std::byte *CPUBuffer::data() noexcept {
    {
        return this->_buffer.get();
    }
}
const std::byte *CPUBuffer::data() const noexcept {
    return this->_buffer.get();
}

// Session
CPUSession::CPUSession() {}

void CPUSession::synchronize() {
    // suppose cpu kernels are already synchronized
    return;
}
std::vector<KernelTiming> CPUSession::collect_kernel_timing() {
    std::vector<KernelTiming> kernel_timings;
    kernel_timings.reserve(this->_kernel_timing.size());

    for (const auto &kernel_timing : this->_kernel_timing) {
        double duration = std::chrono::duration<double, std::milli>(
                              kernel_timing.end - kernel_timing.start)
                              .count();
        kernel_timings.push_back(KernelTiming{kernel_timing.name, duration});
    }
    return kernel_timings;
}

// Backend
CPUBackend::CPUBackend(BackendSpec backend_spec) : Backend(backend_spec) {}
std::unique_ptr<Buffer> CPUBackend::allocate(size_t byte_size) {
    return std::make_unique<CPUBuffer>(byte_size);
}
std::unique_ptr<Session> CPUBackend::create_session() {
    return std::make_unique<CPUSession>();
}

MemoryInfo CPUBackend::memory_info() const {
    // TODO: replace with backend config
    // cpu use predefined hard limit
    // Buffer default to 1 GB, Total working size default to 16GB
    // replace with config
    return MemoryInfo{_backend_spec.max_buffer_bytes, std::nullopt,
                      _backend_spec.recommended_working_size_bytes};
}

} // namespace compute
