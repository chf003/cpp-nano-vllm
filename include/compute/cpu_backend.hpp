#pragma once

#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace compute {

class CPUBuffer : public Buffer {
  public:
    CPUBuffer(DType dtype, size_t size);

    void upload(std::span<const std::byte> src) override;
    void download(std::span<std::byte> dst) const override;

    std::byte *data() noexcept;
    const std::byte *data() const noexcept;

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

    static const CPUBuffer &as_cpubuffer(const Buffer &buffer);
    static CPUBuffer &as_cpubuffer(Buffer &buffer);

  private:
    std::unique_ptr<std::byte[]> _buffer;
};

class CPUSession : public Session {
  public:
    CPUSession();

    void add(const Buffer &a, const Buffer &b, Buffer &out, size_t N) override;
};

class CPUBackend : public Backend {
  public:
    CPUBackend();

    BackendKind kind() const noexcept override { return BackendKind::CPU; };

    std::unique_ptr<Buffer> allocate(DType dtype, size_t bytes) override;
    std::unique_ptr<Session> create_session() override;
};

} // namespace compute
