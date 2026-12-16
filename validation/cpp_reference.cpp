#include "compute/backend.hpp"
#include "kv_cache/kv_cache.hpp"
#include "model/model_runner.hpp"
#include "model/tokenizer.hpp"
#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using json = nlohmann::ordered_json;
using Tokens = std::vector<kv_cache::TokenID>;

struct Generation {
    Tokens prompt_ids;
    Tokens generated_ids;
    std::vector<size_t> logit_rows;
};

void write_logits(std::ostream &binary, const model::ModelOutput &output,
                  size_t num_requests, size_t vocab_size) {
    const auto &logits = output.logits.value();
    if (logits.ndim() != 2 || logits.size(0) != num_requests ||
        logits.size(1) != vocab_size) {
        throw std::runtime_error("Unexpected ModelRunner logits shape");
    }
    // execute() has synchronized Metal's shared buffer.
    const auto values = logits.as_span<compute::DType::Float32>();
    binary.write(reinterpret_cast<const char *>(values.data()),
                 values.size_bytes());
}

void generate(const fs::path &model_dir, const fs::path &input_path,
              const fs::path &output_dir, size_t max_new_tokens) {
    model::ModelSpec spec;
    spec.model_name = "qwen/qwen3-0.6b";
    spec.model_weight_path = (model_dir / "model.safetensors").string();
    spec.load_model_config();
    spec.tokens_per_block = 16;

    if (max_new_tokens == 0 || max_new_tokens > spec.model_max_seq_len) {
        throw std::invalid_argument("Invalid generation limit");
    }
    const auto prompts = json::parse(std::ifstream(input_path));
    if (!prompts.is_array() || prompts.empty()) {
        throw std::invalid_argument("Expected a nonempty JSON array of strings");
    }
    const model::HFTokenizer tokenizer(model_dir);
    const auto eos = tokenizer.eos_token_id();
    scheduler::SchedulerOutput batch{};
    std::vector<Generation> generations(prompts.size());
    size_t num_blocks = 1; // Block zero is padding.
    for (size_t i = 0; i < prompts.size(); ++i) {
        const model::ChatMessage chat[] = {
            {"user", prompts.at(i).get<std::string>()}};
        std::span<const model::ChatMessage> messages{chat};
        auto prompt = tokenizer.encode(
            tokenizer.apply_chat_template(messages, true, false));

        // The final prediction is never fed back into the KV cache.
        const size_t length = prompt.size() + max_new_tokens - 1;
        if (length > spec.model_max_seq_len) {
            throw std::invalid_argument("Request exceeds model context length");
        }
        const size_t count =
            (length + spec.tokens_per_block - 1) / spec.tokens_per_block;
        std::vector<kv_cache::BlockID> blocks(count);
        std::iota(blocks.begin(), blocks.end(), num_blocks);
        num_blocks += count;
        spec.max_blocks = std::max<size_t>(spec.max_blocks, count);
        batch.total_scheduled_tokens += prompt.size();
        generations[i].prompt_ids = prompt;
        const auto id = static_cast<scheduler::RequestID>(i);
        batch.scheduled_requests.push_back(
            {id, std::move(prompt), 0, std::move(blocks)});
    }

    auto backend = compute::create_backend({.kind = compute::BackendKind::Metal});
    kv_cache::KVCacheStorage cache(
        {.num_layers = spec.num_layers,
         .tokens_per_block = spec.tokens_per_block,
         .num_kv_heads = spec.hkv,
         .head_dim = spec.head_dim,
         .dtype = compute::DType::Float32},
        *backend, num_blocks);
    model::ModelRunner runner(*backend, cache, spec);

    std::ofstream binary(output_dir / "cpp_logits.bin", std::ios::binary);
    binary.exceptions(std::ios::failbit | std::ios::badbit);
    size_t row = 0;
    while (!batch.scheduled_requests.empty()) {
        auto output = runner.execute(batch);
        write_logits(binary, output, batch.scheduled_requests.size(),
                     spec.vocab_size);
        const auto sampled = runner.sample(output);

        scheduler::SchedulerOutput next{};
        for (size_t i = 0; i < batch.scheduled_requests.size(); ++i) {
            auto &request = batch.scheduled_requests[i];
            auto &generation = generations.at(request.request_id);
            const auto token = sampled.sampled_tokens.at(i);
            generation.generated_ids.push_back(token);
            generation.logit_rows.push_back(row++);
            if (token == eos || generation.generated_ids.size() == max_new_tokens) {
                continue;
            }
            request.scheduled_start_position +=
                request.scheduled_token_ids.size();
            request.scheduled_token_ids = {token};
            next.scheduled_requests.push_back(std::move(request));
            ++next.total_scheduled_tokens;
        }
        batch = std::move(next);
    }
    binary.close();
    json requests = json::array();
    for (size_t i = 0; i < generations.size(); ++i) {
        const auto &generation = generations[i];
        requests.push_back({
            {"request_id", i},
            {"prompt", prompts[i]},
            {"generated_text", tokenizer.decode(generation.generated_ids)},
            {"generated_ids", generation.generated_ids},
            {"prompt_ids", generation.prompt_ids},
            {"logit_rows", generation.logit_rows},
        });
    }
    std::ofstream result(output_dir / "cpp_result.json");
    result.exceptions(std::ios::failbit | std::ios::badbit);
    result << json{{"requests", requests}}.dump(2) << '\n';
    result.close();
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 5) {
        std::cerr << "Usage: cpp_reference MODEL_DIR INPUT_JSON OUTPUT_DIR "
                     "MAX_NEW_TOKENS\n";
        return 2;
    }
    try {
        generate(argv[1], argv[2], argv[3], std::stoull(argv[4]));
    } catch (const std::exception &error) {
        std::cerr << "Generation failed: " << error.what() << '\n';
        return 1;
    }
}
