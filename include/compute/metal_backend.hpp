#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLBuffer.hpp>
#include <Metal/MTLDevice.hpp>
#include <Metal/Metal.hpp>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

namespace compute {
class MetalBuffer : public Buffer {
  public:
    MetalBuffer(DType dtype, size_t size, MTL::Device &device);

    void upload(std::span<const std::byte> src) override;
    void download(std::span<std::byte> dst) const override;

    MTL::Buffer *data() const noexcept { return this->_buffer.get(); }

    static const MetalBuffer &as_metalbuffer(const Buffer &buffer);
    static MetalBuffer &as_metalbuffer(Buffer &buffer);

  private:
    NS::SharedPtr<MTL::Buffer> _buffer;
};

class MetalSession : public Session {};

class MetalBackend : public Backend {
  public:
    MetalBackend(const std::filesystem::path &metallib_path);

    BackendKind kind() const noexcept override { return BackendKind::Metal; };
    std::unique_ptr<Buffer> allocate(DType dtype, size_t size) override;
    std::unique_ptr<Session> create_session() override;
    MTL::ComputePipelineState *get_pipeline(const std::string_view kernel_name);

  private:
    NS::SharedPtr<MTL::Device> _device;
    NS::SharedPtr<MTL::CommandQueue> _queue;
    NS::SharedPtr<MTL::Library> _library;
    // pipeline is bound to kernel function, better use lazy init instead of
    // initilizing once for all
    // NS::SharedPtr<MTL::ComputePipelineState> _pipeline;
    std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>>
        _pipeline_map;
};

} // namespace compute
