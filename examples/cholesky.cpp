#include "cholesky.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using u32 = uint32_t;
using f32 = float;

double cpu_cholesky_benchmark() {
    u32 N = 1000;
    // A = 1000I + ones
    std::vector<f32> A = std::vector<f32>(N * N, 0);
    for (u32 i = 0; i < N; i++) {
        A[i * N + i] = 1000;
    }
    for (u32 i = 0; i < N * N; i++) {
        A[i] += 1;
    }

    std::vector<f32> y = std::vector<f32>(N, 2000);
    std::vector<f32> x = std::vector<f32>(N);

    auto start = std::chrono::steady_clock::now();
    kernels::cpu_cholesky(A.data(), y.data(), x.data(), N);

    auto end = std::chrono::steady_clock::now();
    double duration =
        std::chrono::duration<double, std::milli>(end - start).count();

    // every solution entry should be 1.
    constexpr f32 tolerance = 1e-4f;
    for (f32 value : x) {
        if (!std::isfinite(value) || std::abs(value - 1.0f) > tolerance) {
            throw std::runtime_error(
                "CPU Cholesky solution must be finite and within 1e-4 of 1");
        }
    }

    return duration;
}

int main() {
    const double duration = cpu_cholesky_benchmark();
    std::cout << "CPU Cholesky (N=1000): " << duration << " ms\n";
}
