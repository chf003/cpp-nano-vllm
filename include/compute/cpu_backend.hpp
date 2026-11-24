#pragma once

#include "compute/backend.hpp"
#include "compute/backend_spec.hpp"
#include <chrono>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace compute {

struct CPUKernelTiming {
    std::string name;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;
};

class CPUBackend : public Backend {
  public:
    CPUBackend(BackendSpec backend_spec);

    BackendKind kind() const noexcept override { return BackendKind::CPU; };

    std::unique_ptr<Buffer> allocate(size_t byte_size) override;
    std::unique_ptr<Session> create_session() override;
    MemoryInfo memory_info() const override;
};

class CPUBuffer : public Buffer {
  public:
    explicit CPUBuffer(size_t byte_size);

    BackendKind kind() const noexcept override { return BackendKind::CPU; };
    size_t size_bytes() const noexcept override { return _size_bytes; }
    void upload(std::span<const std::byte> src,
                size_t byte_offset = 0) override;
    void download(std::span<std::byte> dst,
                  size_t byte_offset = 0) const override;

    std::byte *data() noexcept;
    const std::byte *data() const noexcept;

    std::span<const std::byte> as_span(size_t byte_offset,
                                       size_t length) const override;
    std::span<std::byte> as_span(size_t byte_offset, size_t length) override;

  private:
    size_t _size_bytes;
    std::unique_ptr<std::byte[]> _buffer;
};

class CPUSession : public Session {
  public:
    CPUSession();

    void add(const Tensor &a, const Tensor &b, Tensor &out) override;
    std::vector<KernelTiming> collect_kernel_timing() override;
    void synchronize() override;

  private:
    std::vector<CPUKernelTiming> _kernel_timing;
};

} // namespace compute
