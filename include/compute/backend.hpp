#pragma once

#include "compute/backend_kind.hpp"
#include "compute/backend_spec.hpp"
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace compute {

class Tensor;

struct KernelTiming {
    std::string name;
    double milliseconds;
};

struct MemoryInfo {
    size_t max_buffer_bytes;
    std::optional<size_t> current_allocated_bytes;
    std::optional<size_t> recommended_working_set_bytes;
};

// Backend-owned raw byte storage.
class Buffer {
  public:
    virtual ~Buffer() = default;
    virtual void upload(std::span<const std::byte> src,
                        size_t byte_offset = 0) = 0;
    virtual void download(std::span<std::byte> dst,
                          size_t byte_offset = 0) const = 0;
    virtual BackendKind kind() const noexcept = 0;
    virtual std::span<const std::byte> as_span(size_t byte_offset,
                                               size_t length) const = 0;
    virtual std::span<std::byte> as_span(size_t byte_offset, size_t length) = 0;
    // TODO copy from support cross device data movement
    void copy_from(const Buffer &src) { std::runtime_error("Unimplemented"); }
    virtual size_t size_bytes() const noexcept = 0;
};

class Session {
  public:
    virtual ~Session() = default;

    // Requires matching shapes/dtypes and contiguous tensors on this backend.
    virtual void add(const Tensor &a, const Tensor &b, Tensor &out) {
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
    Backend(BackendSpec backend_spec) : _backend_spec(backend_spec) {}
    virtual ~Backend() = default;
    virtual BackendKind kind() const noexcept = 0;
    virtual std::unique_ptr<Buffer> allocate(size_t byte_size) = 0;
    virtual std::unique_ptr<Session> create_session() = 0;
    virtual MemoryInfo memory_info() const = 0;
    const BackendSpec &spec() const noexcept { return _backend_spec; }

  protected:
    BackendSpec _backend_spec;
};

std::unique_ptr<Backend> create_backend(BackendSpec backend_spec);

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
