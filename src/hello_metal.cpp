#include <Foundation/Foundation.hpp>
#include <Foundation/NSSharedPtr.hpp>
#include <Metal/MTLResource.hpp>
#include <cstddef>
#include <iostream>
#include <Metal/Metal.hpp>


int main(){
    // init device
    auto pool= NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if(!device.get()){
        std::cerr<<"No Metal device available!\n";
        return 1;
    }

    std::cout<<"Metal device: "
        <<device->name()->utf8String() << '\n';

    // init buffer, host data to kernel
    constexpr size_t N = 1024;
    auto aBuffer = NS::TransferPtr(device->newBuffer(N*sizeof(float),MTL::ResourceStorageModeShared));
    float* data = static_cast<float*>(aBuffer->contents());
    for(int i=0;i<N;i++){
        data[i] = static_cast<float>(i);
    }
    std::cout<<"Buffer Length: "<<aBuffer->length()<<std::endl;

    auto bBuffer = NS::TransferPtr(device->newBuffer(N*sizeof(float),MTL::ResourceStorageModeShared));
    data = static_cast<float*>(bBuffer->contents());
    for(int i=0;i<N;i++){
        data[i] = static_cast<float>(i) * 0.5;
    }

    // init result
    float ground_truth_output[1024];
    for(int i=0;i<N;i++){
        ground_truth_output[i] = static_cast<float>(i) * 1.5;
    }
    auto outputBuffer = NS::TransferPtr(device->newBuffer(N*sizeof(float), MTL::ResourceStorageModeShared));

    // init command queue
    auto queue = NS::TransferPtr(device->newCommandQueue());

    // load kernel
    NS::Error* error = nullptr;

    auto library = NS::TransferPtr(
            device->newLibrary(
                NS::String::string(
                    METALLIB_PATH,
                    NS::UTF8StringEncoding
                ),
                &error
            )
        );
    if (!library) throw std::runtime_error("Library load failed");

    auto function = NS::TransferPtr(library->newFunction(NS::String::string(
                    "add_vec_kernel",
                    NS::UTF8StringEncoding
                )));
    if (!function) throw std::runtime_error("Kernel not found");

    // init pipeline
    auto pipeline = NS::TransferPtr(
            device->newComputePipelineState(
                function.get(), &error
            )
        );
    if (!pipeline) throw std::runtime_error("Pipeline failed");

    // launch kernel
    MTL::CommandBuffer* cmd = queue->commandBuffer();
    MTL::ComputeCommandEncoder* encoder =
            cmd->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline.get());
    encoder->setBuffer(aBuffer.get(), 0, 0);
    encoder->setBuffer(bBuffer.get(), 0, 1);
    encoder->setBuffer(outputBuffer.get(), 0, 2);

    auto threads = std::min<NS::UInteger>(
            256, pipeline->maxTotalThreadsPerThreadgroup()
        );
    encoder->dispatchThreads(
            MTL::Size(N, 1, 1),
            MTL::Size(threads, 1, 1)
        );
    encoder->endEncoding();
    cmd->commit();
    cmd->waitUntilCompleted();

    if (cmd->status() != MTL::CommandBufferStatusCompleted)
        throw std::runtime_error("GPU execution failed");

    // check results
    auto* result = static_cast<float*>(outputBuffer->contents());
    for(int i=0; i<N; i++){
        std::cout<<result[i]<<" ";
        if(result[i] != ground_truth_output[i]){
            throw std::runtime_error("Unmatch Result");
        }
    }
    return 0;
}
