#include "compute/backend_spec.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "compute/tensor.hpp"
#include "gtest/gtest.h"
#include "model/model_impls/layers.hpp"
#include "model/model_impls/qwen3.hpp"
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

namespace {

class LayersTest : public ::testing::Test {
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

    compute::Tensor indices(const std::vector<u32> &values) {
        auto tensor = compute::Tensor::empty(
            backend, {values.size()}, compute::DType::Uint32);
        tensor.upload<compute::DType::Uint32>(values);
        return tensor;
    }

    void expect_tensor(const compute::Tensor &tensor,
                       const std::vector<size_t> &shape,
                       const std::vector<float> &expected) {
        session->synchronize();
        EXPECT_EQ(tensor.dtype(), compute::DType::Float32);
        EXPECT_EQ(tensor.shape(), shape);
        std::vector<float> actual(tensor.numel());
        tensor.download<compute::DType::Float32>(actual);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-5f) << "element " << i;
        }
    }
};

TEST_F(LayersTest, EmbeddingLooksUpTokenRows) {
    model::EmbeddingLayer layer(floats({3, 2}, {1, 2, 3, 4, 5, 6}), 3, 2);
    auto input = indices({2, 0, 2});

    auto output = layer.forward(*session, input);

    expect_tensor(output, {3, 2}, {5, 6, 1, 2, 5, 6});
}

TEST_F(LayersTest, LinearProjectsEachRow) {
    model::LinearLayer layer(floats({2, 3}, {1, 0, 2, -1, 3, 1}), 3, 2);
    auto input = floats({2, 3}, {1, 2, 3, -1, 0, 2});

    auto output = layer.forward(*session, input);

    expect_tensor(output, {2, 2}, {7, 8, 3, 3});
}

TEST_F(LayersTest, RMSNormNormalizesAndScalesEachRow) {
    model::RMSNormLayer layer(floats({2}, {2, 3}), 0.5f, 2);
    auto input = floats({2, 2}, {3, 4, 0, 2});

    auto output = layer.forward(*session, input);

    // The two rows have mean squares 12.5 and 2, respectively.
    expect_tensor(output, {2, 2},
                  {6 / std::sqrt(13.0f), 12 / std::sqrt(13.0f),
                   0, 6 / std::sqrt(2.5f)});
    expect_tensor(input, {2, 2}, {3, 4, 0, 2});
}

TEST_F(LayersTest, MLPAppliesSwiGLUAndDownProjection) {
    // gate = x[0], up = x[1], down = [2, -1].
    model::MLPLayer layer(floats({2, 2}, {1, 0, 0, 1}),
                          floats({2, 1}, {2, -1}), 1, 2);
    auto input = floats({2, 2}, {1, 2, -1, 3});

    auto output = layer.forward(*session, input);

    const float first = 2 / (1 + std::exp(-1.0f));
    const float second = -3 / (1 + std::exp(1.0f));
    expect_tensor(output, {2, 2}, {2 * first, -first, 2 * second, -second});
    expect_tensor(input, {2, 2}, {1, 2, -1, 3});
}

TEST_F(LayersTest, GatherSelectsRowsInRequestedOrder) {
    auto input = floats({4, 2}, {10, 11, 20, 21, 30, 31, 40, 41});
    auto rows = indices({3, 1, 3});

    auto output = model::gather(*session, input, rows);

    expect_tensor(output, {3, 2}, {40, 41, 20, 21, 40, 41});
}

TEST_F(LayersTest, AttentionUsesCausalContextAndCachedValues) {
    // Q = K = 0 makes attention uniform over visible tokens; V = input.
    // The output projection scales the two channels by 2 and 3.
    model::AttentionLayer layer(
        floats({6, 2}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1}),
        floats({1}, {1}), floats({2, 2}, {1, 1, 1, 1}),
        floats({2, 2}, {2, 0, 0, 3}), 0.5f, 2, 4, 2, 1, 1, 1);
    auto cache = floats({1, 2, 4, 1, 2}, std::vector<float>(16, 0));
    auto input = floats({2, 2}, {2, 4, 6, 8});
    auto slots = indices({0, 1});
    auto positions = indices({0, 1});
    auto block_table = indices({0}).reshape({1, 1});
    auto requests = indices({0, 0});

    auto output = layer.forward(*session, input, cache, slots, positions,
                                block_table, requests);

    expect_tensor(output, {2, 2}, {4, 12, 8, 18});

    auto next_input = floats({1, 2}, {10, 12});
    auto next_slot = indices({2});
    auto next_position = indices({2});
    auto next_request = indices({0});
    auto decoded = layer.forward(*session, next_input, cache, next_slot,
                                 next_position, block_table, next_request);

    expect_tensor(decoded, {1, 2}, {12, 24});
    expect_tensor(cache, {1, 2, 4, 1, 2},
                  {0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 6, 8, 10, 12, 0, 0});
}

TEST_F(LayersTest, DecoderPreservesResidualWithZeroBranches) {
    model::DecoderBlock block(
        floats({2}, {1, 1}), 0.5f, floats({2}, {1, 1}), 0.5f,
        floats({6, 2}, std::vector<float>(12, 0)), floats({1}, {1}),
        floats({2, 2}, {1, 1, 1, 1}), floats({2, 2}, {1, 0, 0, 1}), 0.5f,
        floats({2, 2}, {0, 0, 0, 0}), floats({2, 1}, {0, 0}),
        1, 2, 2, 2, 1, 1, 1);
    auto input = floats({2, 2}, {2, -3, 4, 1});
    auto cache = floats({1, 2, 2, 1, 2}, std::vector<float>(8, 0));
    auto slots = indices({0, 1});
    auto positions = indices({0, 1});
    auto block_table = indices({0}).reshape({1, 1});
    auto requests = indices({0, 0});

    auto output = block.forward(*session, input, cache, slots, positions,
                                block_table, requests);

    expect_tensor(output, {2, 2}, {2, -3, 4, 1});
    expect_tensor(input, {2, 2}, {2, -3, 4, 1});
}

} // namespace
