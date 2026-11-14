#include "compute/cpu_backend.hpp"
#include "compute/backend.hpp"
#include "compute/cpu_kernels.hpp"
#include "compute/dtype.hpp"
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>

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
void CPUSession::add(const Buffer &a, const Buffer &b, Buffer &out, size_t N) {
    // check dtype match
    if (a.dtype() != b.dtype()) {
        throw std::invalid_argument("Mismatched DType");
    }

    if (a.size() != b.size() || a.size() != out.size() || a.size() != N) {
        throw std::invalid_argument("Mismatched length");
    }

    // get dtype
    dispatch_dtype(a.dtype(), [&]<DType DT>() {
        using T = dtype_t<DT>;
        auto a_span = CPUBuffer::as_cpubuffer(a).as_span<DT>();
        auto b_span = CPUBuffer::as_cpubuffer(b).as_span<DT>();
        auto out_span = CPUBuffer::as_cpubuffer(out).as_span<DT>();

        cpu_kernels::add<T>(a_span, b_span, out_span, N);
    });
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
