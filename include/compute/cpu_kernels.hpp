#pragma once

#include <span>

namespace cpu_kernels {

template <typename T>
void add(std::span<const T> a, std::span<const T> b, std::span<T> output,
         size_t N) {
    for (size_t i = 0; i < N; i++) {
        output[i] = a[i] + b[i];
    }
}

} // namespace cpu_kernels
