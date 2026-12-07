#include "model/model_impls/sampler.hpp"
#include "common.hpp"
#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "matrix_ops.hpp"
#include "model/model_types.hpp"
#include <stdexcept>

namespace model {

compute::Tensor Top1Sampler::sample(compute::Session &session,
                                    ModelOutput &model_output) {
    if (!model_output.logits) {
        throw std::invalid_argument("Empty model output");
    }
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    compute::Tensor &model_output_tensor = model_output.logits.value();
    compute::MetalBuffer &model_output_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            model_output_tensor.data());

    if (model_output_tensor.ndim() != 2) {
        throw std::invalid_argument("Model output shape mismatch");
    }

    u32 R = model_output_tensor.size(0);
    u32 vocab_size = model_output_tensor.size(1);
    if (R == 0 || vocab_size == 0 ||
        model_output_tensor.dtype() != compute::DType::Float32 ||
        !model_output_tensor.is_continuous()) {
        throw std::invalid_argument("invalid model output");
    }
    u64 logit_byte_size =
        vocab_size * compute::dtype_bytes(compute::DType::Float32);

    // call arg max kernel
    compute::MetalSession &metal_session =
        compute::cast_as_subclass<compute::Session, compute::MetalSession>(
            session);
    // get pipeline
    auto &vec_blocked_argmax =
        metal_session.backend().get_pipeline("vec_blocked_argmax");
    auto &vec_reduce_blocked_arg_max =
        metal_session.backend().get_pipeline("vec_reduce_blocked_arg_max");

    auto Pipelines = kernels::VecBlockedArgmax{vec_blocked_argmax,
                                               vec_reduce_blocked_arg_max};

    compute::MetalOpContext ctx = metal_session.op_context();
    compute::Tensor output = compute::Tensor::empty(
        metal_session.backend(), {R}, compute::DType::Uint32);
    compute::MetalBuffer &output_buffer =
        compute::cast_as_subclass<compute::Buffer, compute::MetalBuffer>(
            output.data());

    // TODO: use matrix level argmax
    for (u32 i = 0; i < R; i++) {
        kernels::vec_blocked_argmax(
            ctx, Pipelines,
            kernels::BufferView{&model_output_buffer.data(),
                                model_output_tensor.byte_offset() +
                                    i * logit_byte_size},
            {&output_buffer.data(), i * sizeof(u32)}, vocab_size);
    }
    ctx.submit("sample top1");

    return std::move(output);
}

} // namespace model
