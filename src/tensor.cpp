#include "compute/tensor.hpp"
#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace compute {

Tensor::Tensor(std::shared_ptr<Buffer> buffer, std::vector<size_t> shape,
               DType dtype, size_t offset)
    : _buffer(std::move(buffer)), _dtype(dtype), _shape(std::move(shape)),
      _offset(offset) {
    if (!_buffer) {
        throw std::invalid_argument("Null buffer");
    }

    const size_t bytes = nbytes();
    const size_t element_bytes = dtype_bytes(_dtype);
    const size_t capacity = _buffer->size_bytes();
    // Validate the element offset before converting it to bytes.
    if (offset > capacity / element_bytes ||
        bytes > capacity - offset * element_bytes) {
        throw std::invalid_argument("tensor size exceeds buffer boundary");
    }

    // compute stride
    _stride.resize(_shape.size());
    size_t stride_acc = 1;
    for (size_t i = _shape.size(); i-- > 0;) {
        _stride[i] = stride_acc;
        stride_acc *= _shape[i];
    }

    _backend = _buffer->kind();
};
size_t Tensor::ndim() const noexcept { return this->_shape.size(); }
DType Tensor::dtype() const { return _dtype; }
size_t Tensor::nbytes() const { return checked_bytes(numel(), _dtype); }
size_t Tensor::byte_offset() const { return _offset * dtype_bytes(_dtype); }
size_t Tensor::numel() const {
    // checked multiplication
    // overflow aware
    return checked_mul(_shape);
}
BackendKind Tensor::backend() const noexcept { return _backend; }
size_t Tensor::size(size_t dim) const {
    // ensure dim in bound
    if (dim >= _shape.size()) {
        throw std::out_of_range("Dimension out of tensor bound");
    }
    return this->_shape[dim];
}
const std::vector<size_t> &Tensor::shape() const noexcept {
    return this->_shape;
}
const std::vector<size_t> &Tensor::stride() const noexcept {
    return this->_stride;
}
const Buffer &Tensor::data() const noexcept { return *this->_buffer; }
Buffer &Tensor::data() noexcept { return *this->_buffer; }
size_t Tensor::storage_index(std::span<const size_t> indices) const {
    if (indices.size() != _shape.size()) {
        throw std::invalid_argument("Indices must match tensor dimension");
    }
    size_t index = _offset;

    for (size_t i = 0; i < indices.size(); i++) {
        if (indices[i] >= _shape[i]) {
            throw std::out_of_range("Index out of bound");
        }
        index += _stride[i] * indices[i];
    }

    return index;
}

bool Tensor::is_continuous() const {
    // ensure stride keeps order
    // TODO: dim size = 1 case, stride can be any value
    size_t expected = 1;
    for (size_t i = _stride.size(); i-- > 0;) {
        if (_stride[i] != expected) {
            return false;
        }
        expected *= _shape[i];
    }
    return true;
}
Tensor Tensor::reshape(std::vector<size_t> new_shape) const {
    // TODO: add non-continuous tensor support
    // non-continuous reshape will copy the data and create a new tensor
    if (!this->is_continuous()) {
        throw std::invalid_argument(
            "Only continuous tensor is supported for reshape");
    }
    // ensure size match, continuous
    size_t new_numel = checked_mul(new_shape);
    if (new_numel != numel()) {
        throw std::invalid_argument(
            "Reshape must have same number of elements");
    }
    // share the buffer data, ref count +1 in constructor
    return Tensor(_buffer, new_shape, _dtype, _offset);
}
Tensor Tensor::permute(std::vector<size_t> dims) const {
    // ensure size match
    if (dims.size() != _shape.size()) {
        throw std::invalid_argument("shape dimension mismatch");
    }

    // ensure dims is a valid permutation
    std::vector<bool> seen = std::vector<bool>(_shape.size(), false);
    for (size_t &val : dims) {
        if (val >= _shape.size() || seen[val]) {
            throw std::invalid_argument("Permutation dims invalid");
        }
        seen[val] = true;
    }

    // trigger implicit copy
    Tensor new_tensor = *this;
    for (size_t i = 0; i < _shape.size(); i++) {
        new_tensor._shape[i] = _shape[dims[i]];
        new_tensor._stride[i] = _stride[dims[i]];
    }
    return new_tensor;
}
Tensor Tensor::select(size_t dim, size_t index) const {
    // select fix dim, add index*dim to offset
    // ensure dim in range, index in range
    if (dim >= _shape.size()) {
        throw std::out_of_range("Dimension exceed tensor limit");
    }
    if (index >= _shape[dim]) {
        throw std::out_of_range("Index exceed tensor shape limit");
    }

    // create shape and stride
    std::vector<size_t> new_shape = _shape;
    std::vector<size_t> new_stride = _stride;
    new_shape.erase(new_shape.begin() + dim);
    new_stride.erase(new_stride.begin() + dim);

    auto new_tensor = *this;
    new_tensor._shape = new_shape;
    new_tensor._stride = new_stride;
    new_tensor._offset += _stride[dim] * index;

    return new_tensor;
}
Tensor Tensor::narrow(size_t dim, size_t start, size_t length) const {
    if (dim >= _shape.size()) {
        throw std::out_of_range("Dimension exceed tensor limit");
    }
    if (length == 0) {
        throw std::invalid_argument("Length must larger than 0");
    }
    if (start >= _shape[dim] || length > _shape[dim] - start) {
        throw std::out_of_range("Slice exceed tensor shape limit");
    }

    // create shape and stride
    std::vector<size_t> new_shape = _shape;
    new_shape[dim] = length;
    auto new_tensor = *this;
    new_tensor._shape = new_shape;
    new_tensor._offset += _stride[dim] * start;
    return new_tensor;
}
Tensor Tensor::empty(Backend &backend, std::vector<size_t> shape, DType dtype) {
    // allocate
    const size_t bytes = checked_bytes(checked_mul(shape), dtype);
    std::unique_ptr<Buffer> buffer = backend.allocate(bytes);
    Tensor tensor = Tensor(std::move(buffer), std::move(shape), dtype);
    return tensor;
}

void Tensor::to_device(BackendKind kind, Backend &backend) {
    // Metal already support reading from cpu
    // cuda requires explicit to device operation
    // to device should call buffer.copy_from(),
    // which call cuda/metal memcpy api instead of direct memcpy
    throw std::runtime_error("Unimplemented");
}

size_t checked_mul(std::span<const size_t> shape) {
    size_t numel = 1;
    for (const size_t &dim : shape) {
        size_t result;
        if (dim == 0) {
            throw std::invalid_argument("Zero dimension not allowed");
        }
        if (__builtin_mul_overflow(numel, dim, &result)) {
            throw std::overflow_error("Multiplication overflow");
        }
        numel = result;
    }
    return numel;
}
size_t checked_bytes(size_t numel, DType dtype) {
    const std::array<size_t, 2> factors{numel, dtype_bytes(dtype)};
    return checked_mul(factors);
}
} // namespace compute
