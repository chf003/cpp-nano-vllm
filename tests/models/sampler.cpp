#include "model/model_impls/sampler.hpp"
#include "compute/backend_spec.hpp"
#include "compute/dtype.hpp"
#include "compute/metal_backend.hpp"
#include "compute/tensor.hpp"
#include "model/model_types.hpp"
#include "gtest/gtest.h"
#include <cstddef>
#include <filesystem>
#include <utility>
#include <vector>

namespace {

std::vector<u32> sample_logits(const std::vector<size_t> &shape,
                               const std::vector<float> &logits) {
    compute::MetalBackend backend{compute::BackendSpec{
        .kind = compute::BackendKind::Metal,
        .metallib_path = std::filesystem::path{METALLIB_PATH},
    }};
    auto input =
        compute::Tensor::empty(backend, shape, compute::DType::Float32);
    input.upload<compute::DType::Float32>(logits);
    model::ModelOutput model_output{std::move(input)};

    model::Top1Sampler top1;
    model::Sampler &sampler = top1;
    auto session = backend.create_session();
    auto sampled = sampler.sample(*session, model_output);
    session->synchronize();

    EXPECT_EQ(sampled.dtype(), compute::DType::Uint32);
    EXPECT_EQ(sampled.shape(), std::vector<size_t>{shape[0]});
    std::vector<u32> tokens(sampled.numel());
    sampled.download<compute::DType::Uint32>(tokens);
    return tokens;
}

TEST(Top1SamplerTest, SelectsLargestNegativeLogit) {
    EXPECT_EQ(sample_logits({1, 3}, {-5, -2, -9}), std::vector<u32>{1});
}

TEST(Top1SamplerTest, SamplesEachRowIndependently) {
    const std::vector<float> logits{
        -4, -1, -5, -3, -6, -2, -3, -1, -3, -4, -1, -2,
    };
    const std::vector<u32> expected{1, 3, 2};
    EXPECT_EQ(sample_logits({3, 4}, logits), expected);
}

TEST(Top1SamplerTest, HandlesVocabularyAcrossBlocks) {
    std::vector<float> logits(513, -10);
    logits[100] = -3;
    logits[400] = -2;
    logits[512] = -1;

    EXPECT_EQ(sample_logits({1, 513}, logits), std::vector<u32>{512});
}

TEST(Top1SamplerTest, ChoosesLowestIndexOnTies) {
    EXPECT_EQ(sample_logits({1, 4}, {1, 5, 5, 2}), std::vector<u32>{1});
}

} // namespace
