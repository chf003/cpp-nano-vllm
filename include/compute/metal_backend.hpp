#include "Metal/Metal.hpp"
#include "compute/backend.hpp"
#include <Foundation/NSSharedPtr.hpp>
#include <memory>

namespace compute {
class MetalBuffer : public Buffer {};

class MetalSession : public Session {};

class MetalBackend : public Backend {
  public:
    MetalBackend();

    BackendKind kind() const noexcept override { return BackendKind::Metal; };
    std::unique_ptr<Buffer> allocate(DType dtype, size_t bytes) override;
    std::unique_ptr<Session> create_session() override;

  private:
    NS::SharedPtr<MTL::Device> device;
    
};

} // namespace compute
