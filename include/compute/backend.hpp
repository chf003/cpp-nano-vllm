#pragma once

#include "compute/dtype.hpp"
#include <cmath>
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

inline std::string_view backend_name(BackendKind kind) {
    switch (kind) {
    case compute::BackendKind::CPU:
        return "cpu";
    case compute::BackendKind::Metal:
        return "metal";
    }
    throw std::invalid_argument("Backend not supported");
}

// backend owned memory
class Buffer {
  public:
    virtual ~Buffer() = default;
    virtual void upload(std::span<const std::byte> src,
                        size_t byte_offset = 0) = 0;
    virtual void download(std::span<std::byte> dst,
                          size_t byte_offset = 0) const = 0;
    virtual BackendKind kind() const noexcept = 0;
    virtual std::span<const std::byte> as_span() const noexcept = 0;
    virtual std::span<std::byte> as_span() noexcept = 0;
    // TODO copy from support cross device data movement
    void copy_from(const Buffer &src) { std::runtime_error("Unimplemented"); }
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
        throw std::runtime_error("addition is not supported");
    };
    virtual void synchronize() {
        throw std::runtime_error("Synchronize is not implemented");
    }
    virtual std::vector<KernelTiming> collect_kernel_timing() {
        throw std::runtime_error("collect timing not implemented");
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

template <typename Base, typename Subclass>
const Subclass &cast_as_subclass(const Base &base);

template <typename Base, typename Subclass>
inline const Subclass &cast_as_subclass(const Base &base) {
    const auto *ptr = dynamic_cast<const Subclass *>(&base);
    if (!ptr) {
        throw std::invalid_argument("Subclass Type Mismatch");
    }
    return *ptr;
}

template <typename Base, typename Subclass>
inline Subclass &cast_as_subclass(Base &base) {
    auto *ptr = dynamic_cast<Subclass *>(&base);
    if (!ptr) {
        throw std::invalid_argument("Subclass Type Mismatch");
    }
    return *ptr;
}

} // namespace compute
