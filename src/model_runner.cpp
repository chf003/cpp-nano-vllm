#include "model/model_runner.hpp"
#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "model/model_impls/dummy_model.hpp"
#include "model/model_impls/qwen3.hpp"
#include "model/model_impls/sampler.hpp"
#include "model/model_spec.hpp"
#include "model/model_types.hpp"
#include "model/safe_tensor.hpp"
#include "scheduler/scheduler.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace model {

ModelRunner::ModelRunner(compute::Backend &backend,
                         kv_cache::KVCacheStorage &storage,
                         model::ModelSpec model_spec)
    : _kv_cache_storage(storage), _backend(backend),
      _model_spec(std::move(model_spec)),
      _model(create_model(_model_spec, _backend)),
      _sampler(create_sampler(_model_spec, _backend)) {}

ModelInput ModelRunner::prepare_inputs(
    const scheduler::SchedulerOutput &scheduler_output) {

    // flatten tokens into 1 dim
    std::vector<u32> input_token_ids(scheduler_output.total_scheduled_tokens);
    std::vector<u32> positions(scheduler_output.total_scheduled_tokens);
    std::vector<u32> query_start_loc(
        scheduler_output.scheduled_requests.size() + 1);
    std::vector<u32> slot_mapping(scheduler_output.total_scheduled_tokens);
    std::vector<kv_cache::BlockID> request_block_table(
        scheduler_output.scheduled_requests.size() * max_blocks_per_request(),
        kv_cache::PADDING_BLOCK_ID);

    query_start_loc.back() = scheduler_output.total_scheduled_tokens;

    const kv_cache::KVCacheSpec &kv_cache_spec = _kv_cache_storage.spec();

    // iterate through scheduled requests
    u32 tokens_acc = 0;
    for (size_t i = 0; i < scheduler_output.scheduled_requests.size(); i++) {

        const scheduler::ScheduledRequest &scheduled_request =
            scheduler_output.scheduled_requests[i];

        query_start_loc[i] = u32{tokens_acc};

        // copy from request block id vector
        std::copy(scheduled_request.block_ids.begin(),
                  scheduled_request.block_ids.end(),
                  request_block_table.begin() + max_blocks_per_request() * i);

        for (u32 token_index = 0;
             token_index < scheduled_request.scheduled_token_ids.size();
             token_index += 1) {
            u32 token_position =
                scheduled_request.scheduled_start_position + token_index;
            positions[tokens_acc + token_index] = u32{token_position};
            input_token_ids[tokens_acc + token_index] =
                u32{scheduled_request.scheduled_token_ids[token_index]};

            u32 block_index =
                scheduled_request
                    .block_ids[token_position / kv_cache_spec.tokens_per_block];
            u32 physical_slot = block_index * kv_cache_spec.tokens_per_block +
                                token_position % kv_cache_spec.tokens_per_block;
            slot_mapping[tokens_acc + token_index] = u32{physical_slot};
        }
        tokens_acc += scheduled_request.scheduled_token_ids.size();
    }

    // tensor should be created in model layer
    // compute::Tensor slot_mapping_tensor = compute::Tensor::empty(
    //     _backend, {scheduler_output.total_scheduled_tokens},
    //     compute::DType::Uint64);
    // slot_mapping_tensor.upload<compute::DType::Uint64>(slot_mapping);

    // create model input
    return ModelInput{.input_token_ids = std::move(input_token_ids),
                      .positions = std::move(positions),
                      .query_start_loc = std::move(query_start_loc),
                      .slot_mapping = std::move(slot_mapping),
                      .request_block_table = std::move(request_block_table)};
}

ModelOutput
ModelRunner::execute(const scheduler::SchedulerOutput &scheduler_output) {
    // validate input
    validate_scheduler_output(scheduler_output);

    // if scheduled requests empty, return empty output
    if (scheduler_output.scheduled_requests.empty() ||
        scheduler_output.total_scheduled_tokens == 0) {
        return ModelOutput{std::nullopt};
    }

    // prepare model inputs
    ModelInput model_input = prepare_inputs(scheduler_output);
    // create session
    std::unique_ptr<compute::Session> session = _backend.create_session();
    ModelOutput model_output =
        _model->forward(model_input, *session, _kv_cache_storage);

    // safe empty synchronize
    session->synchronize();
    return model_output;
}

SamplerOutput ModelRunner::sample(ModelOutput &model_output) {
    // create session
    std::unique_ptr<compute::Session> session = _backend.create_session();
    compute::Tensor sampled_token_ids =
        _sampler->sample(*session, model_output);

    session->synchronize();
    // download to cpu
    std::vector<kv_cache::TokenID> token_ids =
        std::vector<kv_cache::TokenID>(sampled_token_ids.size(0));

    sampled_token_ids.download<compute::DType::Uint32>(token_ids);
    return SamplerOutput{std::move(token_ids)};
}

void ModelRunner::validate_scheduler_output(
    const scheduler::SchedulerOutput &scheduler_output) {
    // check scheduler output valid
    size_t num_total_scheduled_tokens = 0;
    size_t tokens_per_block = _kv_cache_storage.spec().tokens_per_block;

    for (const scheduler::ScheduledRequest &scheduled_request :
         scheduler_output.scheduled_requests) {
        if (scheduled_request.scheduled_token_ids.size() == 0) {
            throw std::invalid_argument("Request scheduled token size must >0");
        }
        num_total_scheduled_tokens +=
            scheduled_request.scheduled_token_ids.size();
        // check if blocks valid
        size_t num_total_request_tokens;
        if (__builtin_add_overflow(scheduled_request.scheduled_start_position,
                                   scheduled_request.scheduled_token_ids.size(),
                                   &num_total_request_tokens)) {
            throw std::out_of_range("request tokens exceed boundary");
        }

        if (num_total_request_tokens / tokens_per_block +
                (num_total_request_tokens % tokens_per_block != 0) >
            scheduled_request.block_ids.size()) {
            throw std::invalid_argument("Not enough block reserved");
        }

        // check block id in range
        for (const kv_cache::BlockID &block_id : scheduled_request.block_ids) {
            if (block_id >= _kv_cache_storage.num_blocks() ||
                block_id == kv_cache::PADDING_BLOCK_ID) {
                throw std::out_of_range("Block ID out of range");
            }
        }
        // check overall block size in range
        if (scheduled_request.block_ids.size() > max_blocks_per_request()) {
            throw std::out_of_range("Block table out of range");
        }
    }

    if (num_total_scheduled_tokens != scheduler_output.total_scheduled_tokens) {
        throw std::invalid_argument("scheduled tokens numer mismatch");
    }
}

std::unique_ptr<ModelInterface> create_model(const model::ModelSpec &model_spec,
                                             compute::Backend &backend) {
    // TODO: add model enum
    if (model_spec.model_name == "dummy") {
        return std::make_unique<DummyModel>(model_spec, backend);
    } else if (model_spec.model_name == "qwen/qwen3-0.6b") {
        if (model_spec.model_weight_path == "") {
            // TODO: download from hugging face
            throw std::runtime_error("Model weight file not exist");
        }
        // load weight from file
        std::filesystem::path weight_path(model_spec.model_weight_path);
        SafeTensorReader loader = SafeTensorReader(weight_path);

        // parse weights into tensors
        Qwen3ModelWeight model_weight =
            Qwen3ModelWeight::load_from_weight(loader, backend, model_spec);

        // preload pipelines
        compute::MetalBackend &metal_backend =
            compute::cast_as_subclass<compute::Backend, compute::MetalBackend>(
                backend);
        Qwen3Model::load_pipelines(metal_backend);

        return std::make_unique<Qwen3Model>(model_spec, backend,
                                            std::move(model_weight));
    } else {
        throw std::invalid_argument("Model not supported");
    }
}

std::unique_ptr<Sampler> create_sampler(const model::ModelSpec &model_spec,
                                        compute::Backend &backend) {
    if (model_spec.sampler == "top1") {
        return std::make_unique<Top1Sampler>();
    } else {
        throw std::invalid_argument("sampler not supported");
    }
}

} // namespace model
