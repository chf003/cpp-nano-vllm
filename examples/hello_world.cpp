#include <format>
#include <iostream>
#include <Metal/Metal.hpp>


int main(){
    auto pool= NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());

    std::cout << std::format("Hello World on {}", device->name()->utf8String());
    return 0;
}
