#pragma once

#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include <chrono>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace compute {

struct CPUKernelTiming {
    std::string name;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;
};

class CPUBackend : public Backend {
  public:
    CPUBackend();

    BackendKind kind() const noexcept override { return BackendKind::CPU; };

    std::unique_ptr<Buffer> allocate(DType dtype, size_t size) override;
    std::unique_ptr<Session> create_session() override;
};

class CPUBuffer : public Buffer {
  public:
    CPUBuffer(DType dtype, size_t size);

    BackendKind kind() const noexcept override { return BackendKind::CPU; };
    void upload(std::span<const std::byte> src,
                size_t byte_offset = 0) override;
    void download(std::span<std::byte> dst,
                  size_t byte_offset = 0) const override;

    std::byte *data() noexcept;
    const std::byte *data() const noexcept;

    std::span<const std::byte> as_span() const noexcept override;
    std::span<std::byte> as_span() noexcept override;
    template <DType T> std::span<dtype_t<T>> as_span() {
        if (this->dtype() != T) {
            throw std::invalid_argument("DType mismatch");
        }
        dtype_t<T> *ptr = reinterpret_cast<dtype_t<T> *>(this->data());
        return std::span<dtype_t<T>>(ptr, this->size());
    };
    template <DType T> std::span<const dtype_t<T>> as_span() const {
        if (this->dtype() != T) {
            throw std::invalid_argument("DType mismatch");
        }
        const dtype_t<T> *ptr =
            reinterpret_cast<const dtype_t<T> *>(this->data());
        return std::span<const dtype_t<T>>(ptr, this->size());
    };

  private:
    std::unique_ptr<std::byte[]> _buffer;
};

class CPUSession : public Session {
  public:
    CPUSession();

    void add(const Buffer &a, const Buffer &b, Buffer &out, size_t N) override;
    std::vector<KernelTiming> collect_kernel_timing() override;

  private:
    std::vector<CPUKernelTiming> _kernel_timing;
};

} // namespace compute
