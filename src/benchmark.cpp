#include "compute/backend.hpp"
#include "compute/cpu_backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include <Metal/Metal.hpp>
#include <cstddef>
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
    auto cpu_backend = compute::CPUBackend();
    auto a_buffer_cpu = cpu_backend.allocate(compute::DType::Float32, N);
    auto b_buffer_cpu = cpu_backend.allocate(compute::DType::Float32, N);
    auto out_buffer_cpu = cpu_backend.allocate(compute::DType::Float32, N);
    a_buffer_cpu->upload(std::as_bytes(std::span{avec_f32}));
    b_buffer_cpu->upload(std::as_bytes(std::span{bvec_f32}));
    auto cpu_session = cpu_backend.create_session();
    cpu_session->add(*a_buffer_cpu.get(), *b_buffer_cpu.get(),
                     *out_buffer_cpu.get(), N);
    auto cpu_timings = cpu_session->collect_kernel_timing();
    print_formatted_timings(cpu_timings, "CPU Add Vec F32");

    auto metal_backend =
        compute::MetalBackend(std::filesystem::path{METALLIB_PATH});
    auto a_buffer_metal = metal_backend.allocate(compute::DType::Float32, N);
    auto b_buffer_metal = metal_backend.allocate(compute::DType::Float32, N);
    auto out_buffer_metal = metal_backend.allocate(compute::DType::Float32, N);
    a_buffer_metal->upload(std::as_bytes(std::span{avec_f32}));
    b_buffer_metal->upload(std::as_bytes(std::span{bvec_f32}));
    auto metal_session = metal_backend.create_session();
    metal_session->add(*a_buffer_metal.get(), *b_buffer_metal.get(),
                       *out_buffer_metal.get(), N);
    metal_session->synchronize();
    auto metal_timings = metal_session->collect_kernel_timing();
    print_formatted_timings(metal_timings, "Metal Add Vec F32");
}

int main() { add_benchmark(); }
