#include "compute/cpu_backend.hpp"
#include "compute/backend.hpp"
#include "compute/cpu_kernels.hpp"
#include "compute/dtype.hpp"
#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace compute {

CPUBuffer::CPUBuffer(DType dtype, size_t size) : Buffer(dtype, size) {
    // TODO: confirm the bytes within device limit
    this->_buffer = std::make_unique<std::byte[]>(this->size_bytes());
}

void CPUBuffer::upload(std::span<const std::byte> src) {
    if (src.size_bytes() != this->size_bytes()) {
        throw std::invalid_argument("source size doesn't match target size");
    }

    std::memcpy(this->_buffer.get(), src.data(), src.size_bytes());
}
void CPUBuffer::download(std::span<std::byte> dst) const {
    if (dst.size_bytes() != this->size_bytes()) {
        throw std::invalid_argument("source size doesn't match target size");
    }
    std::memcpy(dst.data(), this->_buffer.get(), dst.size_bytes());
}

std::byte *CPUBuffer::data() noexcept {
    {
        return this->_buffer.get();
    }
}
const std::byte *CPUBuffer::data() const noexcept {
    return this->_buffer.get();
}

const CPUBuffer &CPUBuffer::as_cpubuffer(const Buffer &buffer) {
    const auto *ptr = dynamic_cast<const CPUBuffer *>(&buffer);
    if (!ptr) {
        throw std::invalid_argument("Expected CPU Buffer");
    }
    return *ptr;
}
CPUBuffer &CPUBuffer::as_cpubuffer(Buffer &buffer) {
    auto *ptr = dynamic_cast<CPUBuffer *>(&buffer);
    if (!ptr) {
        throw std::invalid_argument("Expected CPU Buffer");
    }
    return *ptr;
}

// Session
CPUSession::CPUSession() {}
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
CPUBackend::CPUBackend() {}
std::unique_ptr<Buffer> CPUBackend::allocate(DType dtype, size_t size) {
    return std::make_unique<CPUBuffer>(dtype, size);
}
std::unique_ptr<Session> CPUBackend::create_session() {
    return std::make_unique<CPUSession>();
}

} // namespace compute
