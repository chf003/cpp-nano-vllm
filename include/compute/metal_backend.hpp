#include "compute/backend.hpp"
#include "compute/backend_spec.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLCommandBuffer.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/Metal.hpp>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace compute {

struct PendingMetalKernel {
    std::string name;
    NS::SharedPtr<MTL::CommandBuffer> cmd;
};

class MetalBackend : public Backend {
  public:
    MetalBackend(const std::filesystem::path &metallib_path);

    BackendKind kind() const noexcept override { return BackendKind::Metal; };
    std::unique_ptr<Buffer> allocate(size_t byte_size) override;
    std::unique_ptr<Session> create_session() override;
    MTL::ComputePipelineState &get_pipeline(const std::string kernel_name);
    MemoryInfo memory_info() const override;

    MTL::Device &device() const noexcept { return *this->_device.get(); }

  private:
    NS::SharedPtr<MTL::Device> _device;
    NS::SharedPtr<MTL::Library> _library;
    // pipeline is bound to kernel function, better use lazy init instead of
    // initilizing once for all
    // NS::SharedPtr<MTL::ComputePipelineState> _pipeline;
    std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>>
        _pipeline_map;
};

class MetalBuffer : public Buffer {
  public:
    MetalBuffer(size_t byte_size, MTL::Device &device);

    BackendKind kind() const noexcept override { return BackendKind::Metal; };
    size_t size_bytes() const noexcept override { return _size_bytes; }
    void upload(std::span<const std::byte> src,
                size_t byte_offset = 0) override;
    void download(std::span<std::byte> dst,
                  size_t byte_offset = 0) const override;

    std::span<const std::byte> as_span(size_t byte_offset,
                                       size_t length) const override;
    std::span<std::byte> as_span(size_t byte_offset, size_t length) override;

    MTL::Buffer &data() const noexcept { return *this->_buffer.get(); }

  private:
    size_t _size_bytes;
    NS::SharedPtr<MTL::Buffer> _buffer;
};

class MetalSession : public Session {
  public:
    MetalSession(MetalBackend &backend);
    void synchronize() override;
    void add(const Tensor &a, const Tensor &b, Tensor &out) override;
    void track_command(std::string name, MTL::CommandBuffer *cmd);
    std::vector<KernelTiming> collect_kernel_timing() override;

  private:
    MetalBackend &_backend;
    NS::SharedPtr<MTL::CommandQueue> _queue;
    NS::SharedPtr<MTL::CommandBuffer> _last_cmd;
    std::vector<PendingMetalKernel> _pending_kernels;
};

} // namespace compute
