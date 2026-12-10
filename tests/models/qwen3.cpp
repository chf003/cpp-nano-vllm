#include "model/model_impls/qwen3.hpp"
#include "compute/backend_spec.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "compute/tensor.hpp"
#include "kv_cache/kv_cache.hpp"
#include "kv_cache/kv_cache_spec.hpp"
#include "model/model_spec.hpp"
#include "model/model_types.hpp"
#include "model/tokenizer.hpp"
#include "gtest/gtest.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

TEST(Qwen3TokenizerTest, EncodesAndDecodesSpecialTokens) {
    if (!std::filesystem::is_regular_file(QWEN3_TOKENIZER_PATH)) {
        GTEST_SKIP() << "Tokenizer file not found: " << QWEN3_TOKENIZER_PATH;
    }

    const model::HFTokenizer tokenizer{QWEN3_TOKENIZER_PATH};
    const std::pair<const char *, std::uint32_t> special_tokens[] = {
        {"<|endoftext|>", 151643},
        {"<|im_start|>", 151644},
        {"<|im_end|>", 151645}, // EOS in the Qwen3 model config.
    };

    for (const auto &[text, expected_id] : special_tokens) {
        SCOPED_TRACE(text);
        const std::vector<kv_cache::TokenID> ids =
            tokenizer.encode(text, false);
        ASSERT_EQ(ids.size(), 1u);
        EXPECT_EQ(ids[0], expected_id);
        EXPECT_LT(expected_id, tokenizer.vocab_size());

        EXPECT_EQ(tokenizer.decode(ids, false), text);
        EXPECT_TRUE(tokenizer.decode(ids, true).empty());
    }

    const model::ChatMessage chat[] = {{"user", "Hello"}};
    std::span<const model::ChatMessage> messages{chat};
    const std::string user_prompt = "<|im_start|>user\nHello<|im_end|>\n";
    const std::string assistant_prompt =
        user_prompt + "<|im_start|>assistant\n";

    EXPECT_EQ(tokenizer.apply_chat_template(messages, false, true),
              user_prompt);
    EXPECT_EQ(tokenizer.apply_chat_template(messages, true, true),
              assistant_prompt);
    EXPECT_EQ(tokenizer.apply_chat_template(messages, true, false),
              assistant_prompt + "<think>\n\n</think>\n\n");
}

class Qwen3Test : public ::testing::Test {
  protected:
    compute::MetalBackend backend{compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    }};
    std::unique_ptr<compute::Session> session = backend.create_session();

    void SetUp() override { model::Qwen3Model::load_pipelines(backend); }

    compute::Tensor floats(const std::vector<size_t> &shape,
                           const std::vector<float> &values) {
        auto tensor =
            compute::Tensor::empty(backend, shape, compute::DType::Float32);
        tensor.upload<compute::DType::Float32>(values);
        return tensor;
    }

    model::Qwen3Model make_model() {
        // Unit embeddings and epsilon 0.5 leave the first normalization
        // unchanged. Q = K = 0, V = input: attention averages the visible
        // embeddings. The MLP produces zero, so the decoder adds just the
        // attention residual.
        model::Qwen3DecoderBlockWeight decoder{
            .weight_norm_1 = floats({2}, {1, 1}),
            .epsilon_1 = 0.5f,
            .weight_norm_2 = floats({2}, {1, 1}),
            .epsilon_2 = 0.5f,
            .weight_qkv = floats({6, 2}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1}),
            .weight_rms_qk = floats({2, 2}, {1, 1, 1, 1}),
            .weight_out = floats({2, 2}, {1, 0, 0, 1}),
            .rms_epsilon_qk = 0.5f,
            .weight_up = floats({2, 2}, {0, 0, 0, 0}),
            .weight_down = floats({2, 1}, {0, 0}),
        };
        model::Qwen3ModelWeight weights{
            .weight_embedding = floats({3, 2}, {1, 0, 0, 1, -1, 0}),
            .decoder_block_weights = {decoder},
            .weight_final_rms_norm = floats({2}, {1, 1}),
            .rms_epsilon_final_rms_norm = 0.5f,
            // Project [x, y] to logits [x, y, x - y].
            .weight_output = floats({3, 2}, {1, 0, 0, 1, 1, -1}),
        };
        // B=4, one block per request, vocab=3, H=D=2, one head and one layer.
        model::ModelSpec spec{
            .model_name = "Qwen/Qwen3-0.6B",
            .tokens_per_block = 4,
            .max_blocks = 1,
            .vocab_size = 3,
            .embedding_dim = 2,
            .head_dim = 2,
            .hq = 1,
            .hkv = 1,
            .mlp_hidden_dim = 1,
            .num_layers = 1,
            .rope_theta = 10000.0f,
        };
        return model::Qwen3Model(spec, backend, std::move(weights));
    }

    kv_cache::KVCacheStorage make_cache() {
        kv_cache::KVCacheStorage cache(
            kv_cache::KVCacheSpec{
                .num_layers = 1,
                .tokens_per_block = 4,
                .num_kv_heads = 1,
                .head_dim = 2,
                .dtype = compute::DType::Float32,
            },
            backend, 3);
        auto layer = cache.get_layer(0);
        layer.upload<compute::DType::Float32>(
            std::vector<float>(layer.numel(), 0));
        return cache;
    }

    void expect_logits(const model::ModelOutput &output, size_t requests,
                       const std::vector<float> &expected) {
        session->synchronize();
        ASSERT_TRUE(output.logits.has_value());
        const auto &logits = output.logits.value();
        EXPECT_EQ(logits.dtype(), compute::DType::Float32);
        EXPECT_EQ(logits.shape(), (std::vector<size_t>{requests, 3}));
        std::vector<float> actual(logits.numel());
        logits.download<compute::DType::Float32>(actual);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-5f) << "logit " << i;
        }
    }
};

TEST_F(Qwen3Test, SingleTokenProducesExpectedLogits) {
    auto qwen = make_model();
    auto cache = make_cache();
    const model::ModelInput input{
        .input_token_ids = {0},
        .positions = {0},
        .query_start_loc = {0, 1},
        .slot_mapping = {4},
        .request_block_table = {1},
    };

    auto output = qwen.forward(input, *session, cache);

    // The decoder produces [2, 0] before the final normalization.
    const float scale = 2 / std::sqrt(2.5f);
    expect_logits(output, 1, {scale, 0, scale});
}

TEST_F(Qwen3Test, BatchSelectsLastTokenForEachRequest) {
    auto qwen = make_model();
    auto cache = make_cache();
    const model::ModelInput input{
        .input_token_ids = {0, 1, 2},
        .positions = {0, 1, 0},
        .query_start_loc = {0, 2, 3},
        .slot_mapping = {4, 5, 8},
        .request_block_table = {1, 2},
    };

    auto output = qwen.forward(input, *session, cache);

    // Last hidden rows are [0.5, 1.5] and [-2, 0], in request order.
    const float first = 1 / std::sqrt(7.0f);
    const float second = -2 / std::sqrt(2.5f);
    expect_logits(output, 2, {first, 3 * first, -2 * first, second, 0, second});
}

TEST_F(Qwen3Test, CachedDecodeMatchesFullPrefill) {
    auto qwen = make_model();
    auto full_cache = make_cache();
    auto split_cache = make_cache();
    const model::ModelInput full_input{
        .input_token_ids = {0, 1, 2},
        .positions = {0, 1, 2},
        .query_start_loc = {0, 3},
        .slot_mapping = {4, 5, 6},
        .request_block_table = {1},
    };
    const model::ModelInput prefix{
        .input_token_ids = {0, 1},
        .positions = {0, 1},
        .query_start_loc = {0, 2},
        .slot_mapping = {4, 5},
        .request_block_table = {1},
    };
    const model::ModelInput decode{
        .input_token_ids = {2},
        .positions = {2},
        .query_start_loc = {0, 1},
        .slot_mapping = {6},
        .request_block_table = {1},
    };
    // Last hidden row is [-1, 1/3]; its squared RMS plus epsilon is 19/18.
    const float scale = std::sqrt(18.0f / 19.0f);
    const std::vector<float> expected{-scale, scale / 3, -4 * scale / 3};

    auto full = qwen.forward(full_input, *session, full_cache);
    expect_logits(full, 1, expected);

    qwen.forward(prefix, *session, split_cache);
    session->synchronize();
    auto decoded = qwen.forward(decode, *session, split_cache);

    expect_logits(decoded, 1, expected);
}

} // namespace
