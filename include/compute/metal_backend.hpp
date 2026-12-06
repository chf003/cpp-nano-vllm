#pragma once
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
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace compute {

struct PendingMetalKernel {
    std::string name;
    NS::SharedPtr<MTL::CommandBuffer> cmd;
};

struct MetalPipelines {
    virtual ~MetalPipelines() = default;
};

class MetalBackend : public Backend {
  public:
    MetalBackend(BackendSpec backend_spec);

    BackendKind kind() const noexcept override { return BackendKind::Metal; };
    std::unique_ptr<Buffer> allocate(size_t byte_size) override;
    std::unique_ptr<Session> create_session() override;
    MTL::ComputePipelineState &get_pipeline(const std::string kernel_name);
    MetalPipelines &get_preload_pipelines() {
        if (!_pipelines) {
            throw std::runtime_error("Preload pipelines not set");
        }
        return *_pipelines.get();
    }
    void preload_pipelines(std::unique_ptr<MetalPipelines> pipelines) {
        _pipelines = std::move(pipelines);
    }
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
    std::unique_ptr<MetalPipelines> _pipelines;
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

// Context passed in to op
// Principal: Top level
class MetalOpContext {
  public:
    MetalOpContext(NS::SharedPtr<MTL::CommandQueue> &queue,
                   NS::SharedPtr<MTL::CommandBuffer> &last_cmd,
                   std::vector<PendingMetalKernel> &pending_kernels)
        : _queue(queue), _last_cmd(last_cmd),
          _pending_kernels(pending_kernels) {
        _current_cmd = nullptr;
    }

    MetalOpContext(const MetalOpContext &) = delete;
    MetalOpContext &operator=(const MetalOpContext &) = delete;

    MTL::Device *device() { return _queue->device(); }
    MTL::CommandBuffer *command_buffer() {
        if (!_current_cmd) {
            _current_cmd = NS::RetainPtr(_queue->commandBuffer());
        }
        return _current_cmd.get();
    }

    void track_command(std::string name, MTL::CommandBuffer *cmd) {
        auto retained_cmd = NS::RetainPtr(cmd);
        _last_cmd = retained_cmd;

        // add to pending list
        this->_pending_kernels.push_back(
            PendingMetalKernel{std::move(name), std::move(retained_cmd)});
    }
    void submit(std::string name) {
        // skip if cmd already committed, otherwise commit
        // always called by session
        if (!_current_cmd) {
            // op side already submitted and waited the last cmd
            return;
        }

        // submit the and record last cmd
        // wait should be called explicitly through session.synchronize()
        track_command(name, _current_cmd.get());
        _current_cmd->commit();
        _current_cmd = nullptr;
        return;
    }

    void submit_and_wait(std::string name) {
        // always called inside a large op
        // when cpu, gpu sync is required
        if (!_current_cmd) {
            // usually won't happen
            return;
        }
        track_command(name, _current_cmd.get());
        _current_cmd->commit();
        _current_cmd->waitUntilCompleted();
        if (!(_current_cmd->status() == MTL::CommandBufferStatusCompleted)) {
            _current_cmd = nullptr;
            throw std::runtime_error("Metal kernel execution failed");
        }

        _current_cmd = nullptr;
    }

  private:
    NS::SharedPtr<MTL::CommandBuffer> _current_cmd;
    NS::SharedPtr<MTL::CommandQueue> &_queue;
    NS::SharedPtr<MTL::CommandBuffer> &_last_cmd;
    std::vector<PendingMetalKernel> &_pending_kernels;
};

class MetalSession : public Session {
  public:
    MetalSession(MetalBackend &backend);
    void synchronize() override;
    void add(const Tensor &a, const Tensor &b, Tensor &out) override;
    void track_command(std::string name, MTL::CommandBuffer *cmd);
    std::vector<KernelTiming> collect_kernel_timing() override;
    MetalOpContext op_context() {
        return MetalOpContext(_queue, _last_cmd, _pending_kernels);
    }
    MetalBackend &backend() { return _backend; }

  private:
    MetalBackend &_backend;
    NS::SharedPtr<MTL::CommandQueue> _queue;
    NS::SharedPtr<MTL::CommandBuffer> _last_cmd;
    std::vector<PendingMetalKernel> _pending_kernels;
};

} // namespace compute
