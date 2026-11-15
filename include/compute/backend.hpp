#pragma once

#include "compute/dtype.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace compute {

struct KernelTiming {
    std::string name;
    double milliseconds;
};

enum class BackendKind {
    Metal,
    CPU,
};

// backend owned memory
class Buffer {
  public:
    virtual ~Buffer() = default;
    virtual void upload(std::span<const std::byte> src) = 0;
    virtual void download(std::span<std::byte> dst) const = 0;
    size_t size_bytes() const noexcept { return this->_size_bytes; };
    DType dtype() const noexcept { return this->_dtype; };
    size_t size() const noexcept { return this->_size; };

  protected:
    Buffer(DType dtype, size_t size)
        : _dtype(dtype), _size(size),
          _size_bytes(checked_bytes(dtype, size)) {};

  private:
    static size_t checked_bytes(DType dtype, std::size_t size) {
        const size_t bytes_per_dtype = dtype_bytes(dtype);
        if (bytes_per_dtype == 0 ||
            size > std::numeric_limits<size_t>::max() / bytes_per_dtype) {
            throw std::overflow_error("Invalid buffer size");
        }

        return size * bytes_per_dtype;
    };
    size_t _size;
    size_t _size_bytes;
    DType _dtype;
};

class Session {
  public:
    virtual ~Session() = default;

    virtual void add(const Buffer &a, const Buffer &b, Buffer &out, size_t N) {
        throw std::logic_error("addition is not supported");
    };
    virtual void synchronize() {
        throw std::logic_error("Synchronize is not implemented");
    }
    virtual std::vector<KernelTiming> collect_kernel_timing() {
        throw std::logic_error("collect timing not implemented");
    };
};

class Backend {
  public:
    virtual ~Backend() = default;
    virtual BackendKind kind() const noexcept = 0;
    virtual std::unique_ptr<Buffer> allocate(DType dtype, size_t size) = 0;
    virtual std::unique_ptr<Session> create_session() = 0;
};

std::unique_ptr<Backend> create_backend(BackendKind kind);

} // namespace compute
