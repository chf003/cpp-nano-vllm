#include "cholesky.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/Metal.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using u32 = uint32_t;
using f32 = float;

auto make_cholesky_inputs(u32 N) {
    if (N == 0)
        throw std::invalid_argument("N must be positive");

    // A = N*I + ones, y = 2*N*ones, so the solution is x = ones.
    std::vector<f32> A(N * N, 1);
    for (u32 i = 0; i < N; i++) {
        A[i * N + i] += N;
    }
    return std::pair{std::move(A), std::vector<f32>(N, 2.0f * N)};
}

double cpu_cholesky_benchmark(u32 N) {
    auto [A, y] = make_cholesky_inputs(N);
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

double metal_cholesky_benchmark(u32 N, u32 Tile) {
    // Decomposition launches Tile*Tile threads, with a limit of 1024.
    if (Tile == 0 || Tile % 4 != 0 || Tile > 32)
        throw std::invalid_argument(
            "Tile must be a positive multiple of 4 and no greater than 32");

    auto [A, y] = make_cholesky_inputs(N);

    // TODO: use backend, session workflow
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device)
        throw std::runtime_error("No Metal device available");

    auto ABuffer = NS::TransferPtr(device->newBuffer(
        A.data(), N * N * sizeof(f32), MTL::ResourceStorageModeShared));
    auto yBuffer = NS::TransferPtr(device->newBuffer(
        y.data(), N * sizeof(f32), MTL::ResourceStorageModeShared));
    auto xBuffer = NS::TransferPtr(
        device->newBuffer(N * sizeof(f32), MTL::ResourceStorageModeShared));
    if (!ABuffer || !yBuffer || !xBuffer)
        throw std::runtime_error("Metal buffer allocation failed");

    auto queue = NS::TransferPtr(device->newCommandQueue());
    if (!queue)
        throw std::runtime_error("Metal command queue creation failed");

    NS::Error *error = nullptr;
    auto library = NS::TransferPtr(device->newLibrary(
        NS::String::string(METALLIB_PATH, NS::UTF8StringEncoding), &error));
    if (!library)
        throw std::runtime_error("Metal library load failed");

    auto load_pipeline = [&](const char *name) {
        auto function = NS::TransferPtr(library->newFunction(
            NS::String::string(name, NS::UTF8StringEncoding)));
        if (!function)
            throw std::runtime_error(std::string("Metal kernel not found: ") +
                                     name);
        auto pipeline = NS::TransferPtr(
            device->newComputePipelineState(function.get(), &error));
        if (!pipeline)
            throw std::runtime_error(
                std::string("Metal pipeline creation failed: ") + name);
        return pipeline;
    };

    auto l11 = load_pipeline("blocked_cholesky_decompose_solve_L11");
    auto l21 = load_pipeline("blocked_cholesky_decompose_solve_L21");
    auto a22 = load_pipeline("blocked_cholesky_decompose_update_A22");
    auto forward = load_pipeline("solve_lower_triangular_linear_system_x1");
    auto forward_update =
        load_pipeline("solve_lower_triangular_linear_system_update_y2");
    auto backward = load_pipeline("solve_upper_triangular_linear_system_x2");
    auto backward_update =
        load_pipeline("solve_upper_triangular_linear_update_y1");
    kernels::CholeskyPipelines pipelines{*l11.get(),
                                         *l21.get(),
                                         *a22.get(),
                                         *forward.get(),
                                         *forward_update.get(),
                                         *backward.get(),
                                         *backward_update.get()};

    auto *cmd = queue->commandBuffer();
    if (!cmd)
        throw std::runtime_error("Metal command buffer creation failed");

    kernels::blocked_cholesky(cmd, pipelines, ABuffer.get(), yBuffer.get(),
                              xBuffer.get(), N, Tile);
    cmd->commit();
    cmd->waitUntilCompleted();
    if (cmd->status() != MTL::CommandBufferStatusCompleted)
        throw std::runtime_error("Metal Cholesky execution failed");

    const auto *result = static_cast<const f32 *>(xBuffer->contents());
    for (u32 i = 0; i < N; i++) {
        if (!std::isfinite(result[i]) || std::abs(result[i] - 1.0f) > 1e-4f)
            throw std::runtime_error(
                "Metal Cholesky solution must be finite and within 1e-4 of 1");
    }

    return (cmd->GPUEndTime() - cmd->GPUStartTime()) * 1000.0;
}

int main() {
    try {
        constexpr u32 N = 1000;
        constexpr u32 Tile = 32;
        const double cpu_duration = cpu_cholesky_benchmark(N);
        std::cout << "CPU Cholesky (N=" << N << "): " << cpu_duration
                  << " ms\n";
        const double metal_duration = metal_cholesky_benchmark(N, Tile);
        std::cout << "Metal Cholesky (N=" << N << "): " << metal_duration
                  << " ms\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
