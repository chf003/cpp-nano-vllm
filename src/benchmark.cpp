#include "compute/backend.hpp"
#include "compute/backend_spec.hpp"
#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "compute/tensor.hpp"
#include <Metal/Metal.hpp>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <span>
#include <vector>

// format timing report
void print_formatted_timings(std::vector<compute::KernelTiming> &timings,
                             std::string prefix) {
    std::string header(10, '=');
    std::cout << header << prefix << header << std::endl;
    for (const auto &timing : timings) {
        std::cout << timing.name << ": " << timing.milliseconds << "ms\n";
    }
}

// measure addition benchmark
void add_benchmark(const std::size_t N = 102400) {

    std::vector<float> avec_f32(N, 1.0f);
    std::vector<float> bvec_f32(N, 2.0f);

    // cpu add
    auto cpu_backend = compute::CPUBackend(compute::BackendSpec{});
    auto a_cpu =
        compute::Tensor::empty(cpu_backend, {N}, compute::DType::Float32);
    auto b_cpu =
        compute::Tensor::empty(cpu_backend, {N}, compute::DType::Float32);
    auto out_cpu =
        compute::Tensor::empty(cpu_backend, {N}, compute::DType::Float32);
    a_cpu.upload<compute::DType::Float32>(avec_f32);
    b_cpu.upload<compute::DType::Float32>(bvec_f32);
    auto cpu_session = cpu_backend.create_session();
    cpu_session->add(a_cpu, b_cpu, out_cpu);
    auto cpu_timings = cpu_session->collect_kernel_timing();
    print_formatted_timings(cpu_timings, "CPU Add Vec F32");

    auto metal_backend = compute::MetalBackend(compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH}});
    auto a_metal =
        compute::Tensor::empty(metal_backend, {N}, compute::DType::Float32);
    auto b_metal =
        compute::Tensor::empty(metal_backend, {N}, compute::DType::Float32);
    auto out_metal =
        compute::Tensor::empty(metal_backend, {N}, compute::DType::Float32);
    a_metal.upload<compute::DType::Float32>(avec_f32);
    b_metal.upload<compute::DType::Float32>(bvec_f32);
    auto metal_session = metal_backend.create_session();
    metal_session->add(a_metal, b_metal, out_metal);
    metal_session->synchronize();
    auto metal_timings = metal_session->collect_kernel_timing();
    print_formatted_timings(metal_timings, "Metal Add Vec F32");
}

int main() { add_benchmark(); }
