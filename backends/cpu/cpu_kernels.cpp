#include "compute/cpu_kernels.hpp"
#include "compute/backend.hpp"
#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
#include <chrono>
#include <cstddef>
#include <span>

namespace compute {
void CPUSession::add(const Buffer &a, const Buffer &b, Buffer &out, size_t N) {
    // check dtype match
    if (a.dtype() != b.dtype()) {
        throw std::invalid_argument("Mismatched DType");
    }

    if (a.size() != b.size() || a.size() != out.size() || a.size() != N) {
        throw std::invalid_argument("Mismatched length");
    }

    auto start = std::chrono::steady_clock::now();

    // get dtype
    dispatch_dtype(a.dtype(), [&]<DType DT>() {
        using T = dtype_t<DT>;
        auto a_span = cast_as_subclass<Buffer, CPUBuffer>(a).as_span<DT>();
        auto b_span = cast_as_subclass<Buffer, CPUBuffer>(b).as_span<DT>();
        auto out_span = cast_as_subclass<Buffer, CPUBuffer>(out).as_span<DT>();

        compute::add<T>(a_span, b_span, out_span, N);
    });

    auto end = std::chrono::steady_clock::now();
    this->_kernel_timing.push_back(CPUKernelTiming{
        "add_vec_" + std::string{dtype_name(a.dtype())}, start, end});
}

} // namespace compute
