#include "compute/metal_backend.hpp"
#include "conjugate_gradient.hpp"
#include "gemm.hpp"
#include "ols.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct OLSInputs {
    std::vector<f32> X;
    std::vector<f32> y;
    std::vector<f32> expected_x;
};

/**
 * Build row-major X = [I; R] with shape (n_samples, n_features): an
 * n_features x n_features identity block followed by dense random rows
 * sampled uniformly from [-1, 1] with seed 42.
 * Set expected_x[j] = 0.25 * ((j % 9) - 4) and y = X * expected_x.
 * The identity block guarantees full column rank, so the unique solution
 * to min_x ||X*x - y||^2 is expected_x.
 */
OLSInputs make_ols_inputs(u32 n_samples, u32 n_features) {
    if (n_features == 0 || n_samples < n_features)
        throw std::invalid_argument("OLS requires n_samples >= n_features > 0");

    OLSInputs inputs{std::vector<f32>(std::size_t(n_samples) * n_features),
                     std::vector<f32>(n_samples, 0),
                     std::vector<f32>(n_features)};
    for (u32 col = 0; col < n_features; col++) {
        inputs.expected_x[col] = 0.25f * (static_cast<int>(col % 9) - 4);
    }

    std::mt19937 generator(42);
    std::uniform_real_distribution<f32> distribution(-1.0f, 1.0f);
    for (u32 row = 0; row < n_samples; row++) {
        for (u32 col = 0; col < n_features; col++) {
            const f32 value = row < n_features ? (row == col ? 1.0f : 0.0f)
                                               : distribution(generator);
            inputs.X[std::size_t(row) * n_features + col] = value;
            inputs.y[row] += value * inputs.expected_x[col];
        }
    }
    return inputs;
}

double metal_cholesky_ols_benchmark(u32 n_samples, u32 n_features, u32 Tile) {
    // Matrix multiplication and decomposition launch Tile*Tile threads.
    if (Tile == 0 || Tile % 4 != 0 || Tile > 32)
        throw std::invalid_argument(
            "Tile must be a positive multiple of 4 and no greater than 32");

    auto inputs = make_ols_inputs(n_samples, n_features);

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device)
        throw std::runtime_error("No Metal device available");

    auto XBuffer = NS::TransferPtr(
        device->newBuffer(inputs.X.data(), inputs.X.size() * sizeof(f32),
                          MTL::ResourceStorageModeShared));
    auto yBuffer = NS::TransferPtr(
        device->newBuffer(inputs.y.data(), inputs.y.size() * sizeof(f32),
                          MTL::ResourceStorageModeShared));
    auto xBuffer = NS::TransferPtr(
        device->newBuffer(inputs.expected_x.size() * sizeof(f32),
                          MTL::ResourceStorageModeShared));
    if (!XBuffer || !yBuffer || !xBuffer)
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
    auto mm_tn = load_pipeline("mm_tn");
    auto mm_t1d = load_pipeline("mm_t1d");
    kernels::CholeskyPipelines cholesky_pipelines{*l11.get(),
                                                  *l21.get(),
                                                  *a22.get(),
                                                  *forward.get(),
                                                  *forward_update.get(),
                                                  *backward.get(),
                                                  *backward_update.get()};
    kernels::OLSCholeskyPipelines pipelines{cholesky_pipelines, *mm_tn.get(),
                                            *mm_t1d.get()};

    NS::SharedPtr<MTL::CommandBuffer> last_cmd;
    std::vector<compute::PendingMetalKernel> pending_kernels;
    compute::MetalOpContext ctx(queue, last_cmd, pending_kernels);

    // GPU time covers X^T X, X^T y, factorization, and both triangular solves.
    kernels::cholesky_ols(ctx, pipelines, XBuffer.get(), yBuffer.get(),
                          xBuffer.get(), n_samples, n_features, Tile);
    ctx.submit_and_wait("cholesky_ols");

    constexpr f32 tolerance = 1e-4f;
    const auto *result = static_cast<const f32 *>(xBuffer->contents());
    for (u32 i = 0; i < n_features; i++) {
        if (!std::isfinite(result[i]) ||
            std::abs(result[i] - inputs.expected_x[i]) > tolerance)
            throw std::runtime_error(
                "Metal Cholesky OLS coefficient mismatch at feature " +
                std::to_string(i));
    }

    return (last_cmd->GPUEndTime() - last_cmd->GPUStartTime()) * 1000.0;
}

double metal_conjugate_gradient_ols_benchmark(u32 n_samples, u32 n_features,
                                             u32 Tile) {
    // Forming X^T X launches Tile*Tile threads.
    if (Tile == 0 || Tile % 4 != 0 || Tile > 32)
        throw std::invalid_argument(
            "Tile must be a positive multiple of 4 and no greater than 32");

    auto inputs = make_ols_inputs(n_samples, n_features);

    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device)
        throw std::runtime_error("No Metal device available");

    auto XBuffer = NS::TransferPtr(
        device->newBuffer(inputs.X.data(), inputs.X.size() * sizeof(f32),
                          MTL::ResourceStorageModeShared));
    auto yBuffer = NS::TransferPtr(
        device->newBuffer(inputs.y.data(), inputs.y.size() * sizeof(f32),
                          MTL::ResourceStorageModeShared));
    auto xBuffer = NS::TransferPtr(device->newBuffer(
        n_features * sizeof(f32), MTL::ResourceStorageModeShared));
    auto ABuffer = NS::TransferPtr(device->newBuffer(
        std::size_t(n_features) * n_features * sizeof(f32),
        MTL::ResourceStorageModeShared));
    auto bBuffer = NS::TransferPtr(device->newBuffer(
        n_features * sizeof(f32), MTL::ResourceStorageModeShared));
    if (!XBuffer || !yBuffer || !xBuffer || !ABuffer || !bBuffer)
        throw std::runtime_error("Metal buffer allocation failed");

    // CG uses x as its initial guess, so start from zero.
    std::fill_n(static_cast<f32 *>(xBuffer->contents()), n_features, 0.0f);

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

    auto mm_tn = load_pipeline("mm_tn");
    auto mm_t1d = load_pipeline("mm_t1d");
    auto mm_n1d = load_pipeline("mm_n1d");
    auto mm_n1d_b = load_pipeline("mm_n1d_b");
    auto blocked_dot = load_pipeline("blocked_dot_prod");
    auto blocked_self_dot = load_pipeline("blocked_self_dot_prod");
    auto reduce_sum = load_pipeline("vec_reduce_sum");
    auto matrix_update = load_pipeline("matrix_update");

    kernels::GemmTNPipelines gemm_tn_pipelines{*mm_tn.get()};
    kernels::GemmT1dPipelines gemm_t1d_pipelines{*mm_t1d.get()};
    kernels::GemmN1dPipelines gemm_n1d_pipelines{*mm_n1d.get()};
    kernels::GemmN1dBPipelines gemm_n1d_b_pipelines{*mm_n1d_b.get()};
    kernels::VecDotProdPipelines dot_pipelines{
        *blocked_dot.get(), *reduce_sum.get()};
    kernels::VecSelfDotProdPipelines self_dot_pipelines{
        *blocked_self_dot.get(), *reduce_sum.get()};
    kernels::MatrixUpdatePipelines update_pipelines{*matrix_update.get()};
    kernels::ConjugateGradientLinearSystemPipelines pipelines{
        gemm_n1d_b_pipelines, gemm_t1d_pipelines, gemm_n1d_pipelines,
        self_dot_pipelines, dot_pipelines, update_pipelines};

    NS::SharedPtr<MTL::CommandBuffer> last_cmd;
    std::vector<compute::PendingMetalKernel> pending_kernels;
    compute::MetalOpContext ctx(queue, last_cmd, pending_kernels);

    // Solve the normal equations (X^T X)x = X^T y.
    kernels::mm_tn(ctx, gemm_tn_pipelines, XBuffer.get(), XBuffer.get(),
                   ABuffer.get(), n_features, n_samples, n_features, Tile);
    kernels::mm_t1d(ctx, gemm_t1d_pipelines, XBuffer.get(), yBuffer.get(),
                    bBuffer.get(), n_features, n_samples, 256);
    kernels::solve_linear_system_conjugate_gradient(
        ctx, pipelines, ABuffer.get(), xBuffer.get(), bBuffer.get(), n_features);

    constexpr f32 tolerance = 1e-4f;
    const auto *result = static_cast<const f32 *>(xBuffer->contents());
    for (u32 i = 0; i < n_features; i++) {
        if (!std::isfinite(result[i]) ||
            std::abs(result[i] - inputs.expected_x[i]) > tolerance)
            throw std::runtime_error(
                "Metal Conjugate Gradient OLS coefficient mismatch at feature " +
                std::to_string(i));
    }

    // Include normal-equation formation, initialization, and every CG step.
    double duration = 0;
    for (const auto &pending : pending_kernels) {
        duration += (pending.cmd->GPUEndTime() - pending.cmd->GPUStartTime()) *
                    1000.0;
    }
    return duration;
}

int main() {
    try {
        constexpr u32 n_samples = 4096;
        constexpr u32 n_features = 1000;
        constexpr u32 Tile = 32;
        const double cholesky_duration =
            metal_cholesky_ols_benchmark(n_samples, n_features, Tile);
        std::cout << "Metal OLS Cholesky (samples=" << n_samples
                  << ", features=" << n_features << "): " << cholesky_duration
                  << " ms\n";
        const double conjugate_gradient_duration =
            metal_conjugate_gradient_ols_benchmark(n_samples, n_features, Tile);
        std::cout << "Metal OLS Conjugate Gradient (samples=" << n_samples
                  << ", features=" << n_features
                  << "): " << conjugate_gradient_duration
                  << " ms\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
