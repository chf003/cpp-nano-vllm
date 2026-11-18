#pragma once
#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace compute {

class Tensor {

  public:
    Tensor(std::shared_ptr<Buffer> buffer, std::vector<size_t> shape,
           DType dtype, size_t offset = 0);

    size_t ndim() const noexcept;
    BackendKind backend() const noexcept;
    const std::vector<size_t> &shape() const noexcept;
    const std::vector<size_t> &stride() const noexcept;
    size_t size(size_t dim) const;
    size_t numel() const;
    size_t nbytes() const;
    size_t byte_offset() const;
    DType dtype() const;
    bool is_continuous() const;
    Tensor reshape(std::vector<size_t> new_shape) const;
    Tensor select(size_t dim, size_t index) const;
    Tensor narrow(size_t dim, size_t start, size_t length) const;
    Tensor permute(std::vector<size_t> dims) const;
    static Tensor empty(Backend &backend, std::vector<size_t> shape,
                        DType dtype);
    // void upload(std::span<const std::byte> src);
    // void download(std::span<std::byte> dst) const;
    const Buffer &data() const noexcept;
    Buffer &data() noexcept;
    template <DType T> dtype_t<T> at(std::span<const size_t> indices) const {
        // ensure dtype match
        if (_dtype != T) {
            throw std::invalid_argument("DType mismatch");
        }
        size_t index = storage_index(indices);

        // cast bytes
        dtype_t<T> value;
        _buffer->download(std::as_writable_bytes(std::span{&value, size_t{1}}),
                          index * dtype_bytes(_dtype));
        return value;
    }
    template <DType T>
    void upload(std::span<const dtype_t<T>> src, size_t offset = 0) {
        // non-continuous not supported for now
        // TODO: add continuous support, likely stride aware memory copy
        if (!is_continuous()) {
            throw std::runtime_error(
                "non-continuous tensor upload is not supported");
        }
        // check dtype match
        if (_dtype != T) {
            throw std::invalid_argument("Data type mismatch");
        }

        // check size match
        if (offset > numel() || src.size() > numel() - offset) {
            throw std::invalid_argument("Source data size mismatch");
        }

        // convert to bytes
        std::span<const std::byte> src_as_bytes = std::as_bytes(src);
        // call buffer upload
        _buffer->upload(src_as_bytes, (offset + _offset) * dtype_bytes(T));
    }
    template <DType T>
    void download(std::span<dtype_t<T>> dst, size_t offset = 0) const {
        // non-continuous not supported for now
        // TODO: add continuous support, likely stride aware memory copy
        if (!is_continuous()) {
            throw std::runtime_error(
                "non-continuous tensor download is not supported");
        }
        // check dtype match
        if (_dtype != T) {
            throw std::invalid_argument("Data type mismatch");
        }

        // check size match
        if (offset > numel() || dst.size() > numel() - offset) {
            throw std::invalid_argument(
                "Destination data size exceeds boundary");
        }

        // convert to bytes
        std::span<std::byte> dst_as_bytes = std::as_writable_bytes(dst);
        _buffer->download(dst_as_bytes, (offset + _offset) * dtype_bytes(T));
    }
    template <DType T> std::span<dtype_t<T>> as_span() {
        // ensure data type match
        if (_dtype != T) {
            throw std::invalid_argument("Span data type mismatch");
        }
        // ensure is continuous
        if (!is_continuous()) {
            throw std::runtime_error("Tensor must be continuous");
        }
        return compute::as_span<T>(data().as_span(byte_offset(), nbytes()));
    }
    template <DType T> std::span<const dtype_t<T>> as_span() const {
        // ensure data type match
        if (_dtype != T) {
            throw std::invalid_argument("Span data type mismatch");
        }
        // ensure is continuous
        if (!is_continuous()) {
            throw std::runtime_error("Tensor must be continuous");
        }
        return compute::as_span<T>(data().as_span(byte_offset(), nbytes()));
    }
    void to_device(BackendKind kind, Backend &backend);

  private:
    size_t storage_index(std::span<const size_t> indices) const;

    std::shared_ptr<Buffer> _buffer;
    DType _dtype;
    std::vector<size_t> _shape;
    // Storage offset and strides are measured in elements.
    size_t _offset;
    std::vector<size_t> _stride;
    BackendKind _backend;
};

size_t checked_mul(std::span<const size_t> shape);
size_t checked_bytes(size_t numel, DType dtype);

} // namespace compute
