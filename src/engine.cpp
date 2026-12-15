#include "engine/engine.hpp"
#include "compute/backend.hpp"
#include "compute/metal_backend.hpp"
#include "engine/engine_spec.hpp"
#include "kv_cache/kv_block.hpp"
#include "kv_cache/kv_cache.hpp"
#include "model/model_runner.hpp"
#include "model/model_types.hpp"
#include "model/tokenizer.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler.hpp"
#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace engine {

size_t inject_runtime_configs(EngineSpec &spec, compute::Backend &backend) {
    // inject config at runtime
    // estimate max allocatable gpu memory, max blocks

    // get memory info
    compute::MemoryInfo memory_info = backend.memory_info();

    // get max allocatable bytes
    const size_t allocated = memory_info.current_allocated_bytes.value_or(0);
    const size_t working = memory_info.recommended_working_set_bytes;
    const size_t weights = spec.model_spec.model_weight_bytes;
    if (allocated >= working || weights >= working - allocated) {
        throw std::runtime_error("Insufficient memory for model");
    }

    const size_t available_bytes = working - allocated - weights;
    size_t max_buffer_size = memory_info.max_buffer_bytes;

    // update kv cache spec
    spec.kv_cache_spec.num_layers = spec.model_spec.num_layers;
    spec.kv_cache_spec.head_dim = spec.model_spec.head_dim;
    spec.kv_cache_spec.num_kv_heads = spec.model_spec.hkv;

    // update scheduler spec
    const size_t budget = static_cast<size_t>(
        available_bytes *
        static_cast<double>(spec.kv_cache_memory_utilization));
    const size_t num_blocks =
        std::min(budget / spec.kv_cache_spec.bytes_per_global_block(),
                 max_buffer_size / spec.kv_cache_spec.bytes_per_layer_block());
    if (num_blocks < 2) {
        throw std::runtime_error("Insufficient KV cache memory");
    }

    size_t max_sequence_length =
        std::min({spec.model_spec.model_max_seq_len,
                  (num_blocks - 1) * spec.kv_cache_spec.tokens_per_block});
    spec.scheduler_spec.max_seq_len = max_sequence_length;
    spec.scheduler_spec.max_new_tokens = spec.global_max_new_tokens;

    // update model spec
    spec.model_spec.tokens_per_block = spec.kv_cache_spec.tokens_per_block;
    spec.model_spec.max_blocks =
        (max_sequence_length + spec.kv_cache_spec.tokens_per_block - 1) /
        spec.kv_cache_spec.tokens_per_block;

    spec.validate();
    return num_blocks;
}

LLMEngine::LLMEngine(std::string path) {
    // load config
    const auto root = YAML::LoadFile(path);
    if (!root["engine"]) {
        throw std::invalid_argument(
            "Missing required engine configuration section");
    }
    _engine_spec = EngineSpec::from_yaml(root["engine"]);

    // init backend
    _backend = compute::create_backend(_engine_spec.backend_spec);

    size_t num_blocks = inject_runtime_configs(_engine_spec, *_backend);

    // init scheduler, kv cache, model runner
    _kv_cache_manager = std::make_unique<kv_cache::KVCacheManager>(
        _engine_spec.kv_cache_spec, *_backend, num_blocks);
    _scheduler = std::make_unique<scheduler::Scheduler>(
        *_kv_cache_manager, _engine_spec.scheduler_spec);
    _model_runner = std::make_unique<model::ModelRunner>(
        *_backend, _kv_cache_manager->storage(), _engine_spec.model_spec);

    // request id generator
    _id_generator = RequestIDGenerator();

    // tokenizer
    if (_engine_spec.tokenizer_path == "") {
        // suppose model weight path always not "", set in model runner
        // initialization otherwise
        _engine_spec.tokenizer_path =
            std::filesystem::path(_engine_spec.model_spec.model_weight_path)
                .parent_path()
                .string();
    }
    _tokenizer =
        std::make_unique<model::HFTokenizer>(_engine_spec.tokenizer_path);
    _scheduler->spec().eos_token_id = _tokenizer->eos_token_id();
}

std::optional<scheduler::RequestID>
LLMEngine::add_request(const InputRequest &input) {
    if (input.messages.empty() || input.generation_config.max_new_tokens == 0) {
        return std::nullopt;
    }

    std::span<const model::ChatMessage> messages{input.messages};
    const auto prompt = _tokenizer->apply_chat_template(
        messages, /*add_generation_prompt=*/true,
        input.generation_config.enable_thinking);
    auto token_ids = _tokenizer->encode(prompt);
    size_t num_prompt_tokens = token_ids.size();
    if (num_prompt_tokens == 0 ||
        num_prompt_tokens >= _engine_spec.scheduler_spec.max_seq_len) {
        return std::nullopt;
    }

    scheduler::Request request =
        scheduler::Request{.request_id = _id_generator.get_id(prompt),
                           .token_ids = std::move(token_ids),
                           .num_prompt_tokens = num_prompt_tokens,
                           .generation_config = input.generation_config};

    const auto request_id = request.request_id;
    if (!_scheduler->add_request(std::move(request))) {
        return std::nullopt;
    }
    return request_id;
}

std::vector<scheduler::FinishedRequest> LLMEngine::step() {
    // schedule continuous batch
    scheduler::SchedulerOutput scheduler_output = _scheduler->schedule();
    if (scheduler_output.scheduled_requests.empty()) {
        return {};
    }
    // forward to model runner
    model::ModelOutput model_output = _model_runner->execute(scheduler_output);
    // sample
    model::SamplerOutput sampler_output = _model_runner->sample(model_output);
    return _scheduler->update_from_model_output(sampler_output,
                                                scheduler_output);
}

std::vector<std::string>
LLMEngine::generate(const std::vector<InputRequest> &inputs) {
    if (_scheduler->has_unfinished_request()) {
        throw std::logic_error("generate requires an idle engine");
    }

    std::vector<std::string> results(inputs.size());
    std::unordered_map<scheduler::RequestID, size_t> request_indices;

    for (size_t i = 0; i < inputs.size(); ++i) {
        auto request_id = add_request(inputs[i]);
        if (!request_id) {
            throw std::invalid_argument("Invalid input");
        }
        request_indices.emplace(*request_id, i);
    }

    while (_scheduler->has_unfinished_request()) {
        for (const auto &finished : step()) {
            results.at(request_indices.at(finished.request_id)) =
                _tokenizer->decode(finished.generated_token_ids);
        }
    }
    return results;
}

} // namespace engine
