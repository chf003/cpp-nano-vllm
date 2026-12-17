#include "compute/backend.hpp"
#include "kv_cache/kv_cache.hpp"
#include "model/model_runner.hpp"
#include "scheduler/scheduler.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <format>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;
using Requests = std::vector<scheduler::Request>;

struct BenchmarkCase {
    size_t batch_size;
    size_t prompt_length;
    size_t output_length;
};

constexpr BenchmarkCase cases[] = {
    {1, 32, 128},  {1, 256, 128}, {1, 1024, 128},
    {4, 256, 128}, {8, 256, 128}, {16, 256, 128},
};
constexpr size_t tokens_per_block = 16;
constexpr size_t repetitions = 5;

struct Timing {
    double prefill_ms;
    double decode_ms;
};

Requests make_requests(BenchmarkCase test, std::mt19937 &rng,
                       size_t vocab_size) {
    Requests requests;
    for (scheduler::RequestID id = 0; id < test.batch_size; ++id) {
        std::vector<kv_cache::TokenID> tokens(test.prompt_length);
        for (auto &token : tokens) {
            token = rng() % vocab_size;
        }
        requests.push_back({.request_id = id,
                            .token_ids = std::move(tokens),
                            .num_prompt_tokens = test.prompt_length,
                            .generation_config = {
                                .max_new_tokens = test.output_length}});
    }
    return requests;
}

Timing run_once(scheduler::Scheduler &scheduler, model::ModelRunner &runner,
                BenchmarkCase test, Requests requests,
                size_t expected_cached_tokens) {
    // The whole batch must reach its first token in the same step.
    auto &spec = scheduler.spec();
    spec.max_chunked_prefill_tokens =
        std::min(size_t{256}, spec.max_num_batch_tokens / test.batch_size);

    const auto start = Clock::now();
    for (auto &request : requests) {
        if (!scheduler.add_request(std::move(request))) {
            throw std::runtime_error("Scheduler rejected a benchmark request");
        }
    }

    // Check the initial cache state and keep a single position for the batch.
    size_t position = expected_cached_tokens;
    auto step = [&]() {
        auto batch = scheduler.schedule();
        if (batch.scheduled_requests.size() != test.batch_size) {
            throw std::runtime_error(
                "Expected the entire batch to be scheduled");
        }
        const auto count =
            batch.scheduled_requests.front().scheduled_token_ids.size();
        for (const auto &request : batch.scheduled_requests) {
            if (request.scheduled_start_position != position ||
                request.scheduled_token_ids.size() != count) {
                throw std::runtime_error(
                    "Unexpected prefix reuse or uneven batch");
            }
        }
        position += count;

        auto output = runner.execute(batch);
        auto sampled = runner.sample(output);
        return scheduler.update_from_model_output(sampled, batch);
    };

    // The final prefill chunk also produces the first output token.
    while (position < test.prompt_length) {
        step();
    }
    const auto first_token = Clock::now();

    std::vector<scheduler::FinishedRequest> finished;
    while (scheduler.has_unfinished_request()) {
        finished = step();
    }
    const auto end = Clock::now();

    if (finished.size() != test.batch_size) {
        throw std::runtime_error(
            "Expected the entire batch to finish together");
    }
    for (const auto &request : finished) {
        if (request.generated_token_ids.size() != test.output_length) {
            throw std::runtime_error("Unexpected output length");
        }
    }
    return {Milliseconds(first_token - start).count(),
            Milliseconds(end - first_token).count()};
}

using Samples = std::array<Timing, repetitions>;

void print_result(BenchmarkCase test, std::string_view cache, Samples samples) {
    std::ranges::sort(samples, {}, &Timing::prefill_ms);
    const double ttft_ms = samples[repetitions / 2].prefill_ms;
    std::ranges::sort(samples, {}, &Timing::decode_ms);
    const double decode_ms = samples[repetitions / 2].decode_ms;

    // Effective prefill throughput includes prompt tokens served from cache.
    const double prefill =
        1000.0 * test.batch_size * test.prompt_length / ttft_ms;
    const double decode =
        1000.0 * test.batch_size * (test.output_length - 1) / decode_ms;
    std::cout << std::format(
        "{:<5} {:>5} {:>6} {:>6} {:>15.2f} {:>14.2f} {:>10.2f}\n", cache,
        test.batch_size, test.prompt_length, test.output_length, prefill,
        decode, ttft_ms);
}

void benchmark(const char *weights) {
    model::ModelSpec model_spec;
    model_spec.model_name = "qwen/qwen3-0.6b";
    model_spec.model_weight_path = weights;
    model_spec.load_model_config();
    model_spec.tokens_per_block = tokens_per_block;

    // Fit the largest batch without preemption. Block 0 is padding.
    size_t num_blocks = 1;
    scheduler::SchedulerSpec spec{.max_num_batch_tokens = 512,
                                  .max_num_running_reqs = 16};
    for (const auto &test : cases) {
        const size_t length = test.prompt_length + test.output_length;
        const size_t blocks =
            (length + tokens_per_block - 1) / tokens_per_block;
        num_blocks = std::max(num_blocks, 1 + test.batch_size * blocks);
        spec.max_seq_len = std::max(spec.max_seq_len, length);
    }
    model_spec.max_blocks =
        (spec.max_seq_len + tokens_per_block - 1) / tokens_per_block;
    spec.eos_token_id.reset(); // Always generate the requested output length.

    auto backend =
        compute::create_backend({.kind = compute::BackendKind::Metal});
    kv_cache::KVCacheManager cache({.num_layers = model_spec.num_layers,
                                    .tokens_per_block = tokens_per_block,
                                    .num_kv_heads = model_spec.hkv,
                                    .head_dim = model_spec.head_dim},
                                   *backend, num_blocks);
    scheduler::Scheduler scheduler(cache, spec);
    model::ModelRunner runner(*backend, cache.storage(), model_spec);

    std::mt19937 rng(42);
    constexpr BenchmarkCase warmup{1, 256, 8};
    for (int i = 0; i < 3; ++i) {
        auto requests = make_requests(warmup, rng, model_spec.vocab_size);
        run_once(scheduler, runner, warmup, std::move(requests), 0);
    }

    std::cout << "Qwen3-0.6B | Metal | FP32 | median of " << repetitions
              << " runs\n"
              << "Cache Batch  Input Output Prefill (tok/s) "
                 "Decode (tok/s)  TTFT (ms)\n"
              << std::flush;
    for (const auto &test : cases) {
        // Prefix reuse leaves at least one prompt token for the model.
        const size_t cached =
            (test.prompt_length - 1) / tokens_per_block * tokens_per_block;
        Samples cold, warm;
        for (size_t i = 0; i < repetitions; ++i) {
            auto requests = make_requests(test, rng, model_spec.vocab_size);
            cold[i] = run_once(scheduler, runner, test, requests, 0);
            warm[i] =
                run_once(scheduler, runner, test, std::move(requests), cached);
        }
        print_result(test, "cold", cold);
        print_result(test, "warm", warm);
        std::cout << std::flush;
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        benchmark(argc > 1 ? argv[1]
                           : ".cache/weights/qwen3-0.6b/model.safetensors");
    } catch (const std::exception &error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
