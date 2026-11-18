#include "compute/cpu_kernels.hpp"
#include "compute/backend.hpp"
#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
#include "compute/tensor.hpp"
#include <chrono>
#include <cstddef>
#include <span>

namespace compute {
void CPUSession::add(const Tensor &a, const Tensor &b, Tensor &out) {
    if (a.backend() != BackendKind::CPU || b.backend() != BackendKind::CPU ||
        out.backend() != BackendKind::CPU) {
        throw std::invalid_argument("Addition requires CPU tensors");
    }
    // check dtype match
    if (a.dtype() != b.dtype() || a.dtype() != out.dtype()) {
        throw std::invalid_argument("Mismatched DType");
    }

    if (a.shape() != b.shape() || a.shape() != out.shape()) {
        throw std::invalid_argument("Mismatched shape");
    }
    if (!a.is_continuous() || !b.is_continuous() || !out.is_continuous()) {
        throw std::invalid_argument("Addition requires continuous tensors");
    }

    auto start = std::chrono::steady_clock::now();

    // get dtype
    dispatch_dtype(a.dtype(), [&]<DType DT>() {
        using T = dtype_t<DT>;
        auto a_span = compute::as_span<DT>(
            a.data().as_span().subspan(a.byte_offset(), a.nbytes()));
        auto b_span = compute::as_span<DT>(
            b.data().as_span().subspan(b.byte_offset(), b.nbytes()));
        auto out_span = compute::as_span<DT>(
            out.data().as_span().subspan(out.byte_offset(), out.nbytes()));

        compute::add<T>(a_span, b_span, out_span, a.numel());
    });

    auto end = std::chrono::steady_clock::now();
    this->_kernel_timing.push_back(CPUKernelTiming{
        "add_vec_" + std::string{dtype_name(a.dtype())}, start, end});
}

} // namespace compute
