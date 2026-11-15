#include "compute/cpu_kernels.hpp"
#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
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

    // get dtype
    dispatch_dtype(a.dtype(), [&]<DType DT>() {
        using T = dtype_t<DT>;
        auto a_span = CPUBuffer::as_cpubuffer(a).as_span<DT>();
        auto b_span = CPUBuffer::as_cpubuffer(b).as_span<DT>();
        auto out_span = CPUBuffer::as_cpubuffer(out).as_span<DT>();

        compute::add<T>(a_span, b_span, out_span, N);
    });
}

} // namespace compute
