#include "compute/cpu_backend.hpp"
#include "kv_cache/kv_cache.hpp"
#include "model/model_types.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler.hpp"
#include "gtest/gtest.h"
#include <algorithm>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

class SchedulerTest : public ::testing::Test {
  protected:
    compute::CPUBackend backend{compute::BackendSpec{}};
    kv_cache::KVCacheSpec cache_spec{1, 4, 1, 1, compute::DType::Float32};
    // Four usable blocks plus the reserved padding block.
    kv_cache::KVCacheManager cache{cache_spec, backend, 5};

    scheduler::Request make_request(
        scheduler::RequestID id, size_t num_tokens,
        scheduler::RequestStatus status = scheduler::RequestStatus::WAITING) {
        return {.request_id = id,
                .token_ids = std::vector<kv_cache::TokenID>(num_tokens, id),
                .num_prompt_tokens = num_tokens,
                .status = status};
    }

    // Seed progress directly for tests that exercise scheduling alone.
    bool seed_running(scheduler::Scheduler &scheduler,
                      kv_cache::KVCacheManager &manager,
                      scheduler::Request request, size_t num_computed_tokens) {
        request.num_computed_tokens = num_computed_tokens;
        request.status = scheduler::RequestStatus::RUNNING;
        if (!manager.reserve(request, num_computed_tokens)) {
            return false;
        }
        const auto request_id = request.request_id;
        const bool inserted =
            scheduler._requests.try_emplace(request_id, std::move(request))
                .second;
        if (!inserted) {
            return false;
        }
        scheduler._running.push_back(request_id);
        return true;
    }

    void
    expect_output(const scheduler::Scheduler &scheduler,
                  const scheduler::SchedulerOutput &output,
                  std::initializer_list<std::pair<scheduler::RequestID, size_t>>
                      expected) {
        ASSERT_EQ(output.scheduled_requests.size(), expected.size());
        std::set<scheduler::RequestID> request_ids;
        size_t total = 0;
        auto expected_request = expected.begin();
        for (const auto &scheduled : output.scheduled_requests) {
            const auto token_count = scheduled.scheduled_token_ids.size();
            EXPECT_EQ(scheduled.request_id, expected_request->first);
            EXPECT_EQ(token_count, expected_request->second);
            EXPECT_GT(token_count, 0);
            EXPECT_TRUE(request_ids.insert(scheduled.request_id).second);
            total += token_count;
            ++expected_request;
        }
        EXPECT_EQ(output.total_scheduled_tokens, total);
        EXPECT_LE(total, scheduler._spec.max_num_batch_tokens);
    }
};

TEST_F(SchedulerTest, RejectsInvalidRequestsWithoutAllocatingBlocks) {
    scheduler::Scheduler scheduler{
        cache, {6, 2, 4, cache.max_cache_tokens()}};
    auto mismatched = make_request(4, 3);
    mismatched.num_prompt_tokens = 2;

    EXPECT_FALSE(scheduler.add_request(make_request(1, 0)));
    EXPECT_FALSE(scheduler.add_request(make_request(2, 16)));
    EXPECT_FALSE(scheduler.add_request(make_request(3, 17)));
    EXPECT_FALSE(scheduler.add_request(mismatched));
    expect_output(scheduler, scheduler.schedule(), {});
    EXPECT_EQ(cache.num_free_blocks(), 4);

    ASSERT_TRUE(scheduler.add_request(make_request(5, 15)));
    expect_output(scheduler, scheduler.schedule(), {{5, 4}});
}

TEST_F(SchedulerTest, RespectsTokenBudgetAndChunkLimit) {
    scheduler::Scheduler scheduler{
        cache, {6, 2, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(scheduler.add_request(make_request(1, 9)));
    ASSERT_TRUE(scheduler.add_request(make_request(2, 3)));

    const auto output = scheduler.schedule();

    expect_output(scheduler, output, {{1, 4}, {2, 2}});
    EXPECT_EQ(output.scheduled_requests.at(0).block_ids.size(), 1);
    EXPECT_EQ(output.scheduled_requests.at(1).block_ids.size(), 1);
    EXPECT_EQ(cache.num_free_blocks(), 2);
}

TEST_F(SchedulerTest, RespectsRunningTokenBudgetAndChunkLimit) {
    scheduler::Scheduler scheduler{
        cache, {6, 2, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(1, 13), 4));
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(2, 7), 4));

    const auto output = scheduler.schedule();

    expect_output(scheduler, output, {{1, 4}, {2, 2}});
    EXPECT_EQ(output.scheduled_requests.at(0).block_ids.size(), 2);
    EXPECT_EQ(output.scheduled_requests.at(1).block_ids.size(), 2);
    EXPECT_EQ(cache.num_free_blocks(), 0);
}

TEST_F(SchedulerTest, SchedulesRunningRequestsBeforeWaitingExactlyOnce) {
    scheduler::Scheduler scheduler{
        cache, {2, 3, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(1, 4), 3));
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(2, 4), 3));
    const auto waiting = make_request(3, 1);
    ASSERT_TRUE(scheduler.add_request(waiting));

    expect_output(scheduler, scheduler.schedule(), {{1, 1}, {2, 1}});
    EXPECT_FALSE(cache.request_blocks(waiting).has_value());
    ASSERT_EQ(scheduler._waiting.size(), 1);
    EXPECT_EQ(scheduler._waiting.front(), 3);
}

TEST_F(SchedulerTest, RespectsRunningRequestLimit) {
    scheduler::Scheduler scheduler{
        cache, {6, 2, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(scheduler.add_request(make_request(1, 1)));
    ASSERT_TRUE(scheduler.add_request(make_request(2, 1)));
    ASSERT_TRUE(scheduler.add_request(make_request(3, 1)));

    expect_output(scheduler, scheduler.schedule(), {{1, 1}, {2, 1}});
    EXPECT_EQ(scheduler._running.size(), 2);
    ASSERT_EQ(scheduler._waiting.size(), 1);
    EXPECT_EQ(scheduler._waiting.front(), 3);
    EXPECT_EQ(cache.num_free_blocks(), 2);
}

TEST_F(SchedulerTest, SchedulesOnlyUncachedPrefixTokens) {
    auto source = make_request(9, 8);
    ASSERT_TRUE(cache.reserve(source, 8));
    source.num_computed_tokens = 8;
    cache.cache_computed_blocks(source);
    const auto source_blocks = cache.request_blocks(source).value();
    const std::vector<kv_cache::BlockID> cached_ids(source_blocks.begin(),
                                                    source_blocks.end());
    cache.free_request(source);

    scheduler::Scheduler scheduler{
        cache, {6, 2, 4, cache.max_cache_tokens()}};
    auto request = make_request(1, 10);
    std::fill_n(request.token_ids.begin(), 8, 9);
    ASSERT_TRUE(scheduler.add_request(request));

    const auto output = scheduler.schedule();

    expect_output(scheduler, output, {{1, 2}});
    const auto &scheduled = output.scheduled_requests.at(0);
    EXPECT_EQ(scheduled.scheduled_start_position, 8);
    EXPECT_EQ(scheduled.scheduled_token_ids,
              (std::vector<kv_cache::TokenID>{1, 1}));
    ASSERT_EQ(scheduled.block_ids.size(), 3);
    EXPECT_EQ(scheduled.block_ids[0], cached_ids[0]);
    EXPECT_EQ(scheduled.block_ids[1], cached_ids[1]);
    EXPECT_EQ(scheduler._requests.at(request.request_id).num_computed_tokens,
              8);
    EXPECT_EQ(cache.num_free_blocks(), 1);
}

TEST_F(SchedulerTest, RollsBackFailedWaitingAllocationAndRetries) {
    // Two usable blocks plus padding.
    kv_cache::KVCacheManager small_cache{cache_spec, backend, 3};
    auto source = make_request(9, 4);
    ASSERT_TRUE(small_cache.reserve(source, 4));
    source.num_computed_tokens = 4;
    small_cache.cache_computed_blocks(source);
    small_cache.free_request(source);
    const auto blocker = make_request(8, 4);
    ASSERT_TRUE(small_cache.reserve(blocker, 4));

    scheduler::Scheduler scheduler{
        small_cache, {4, 2, 4, small_cache.max_cache_tokens()}};
    auto request = make_request(1, 5);
    std::fill_n(request.token_ids.begin(), 4, 9);
    ASSERT_TRUE(scheduler.add_request(request));

    expect_output(scheduler, scheduler.schedule(), {});
    EXPECT_FALSE(small_cache.request_blocks(request).has_value());
    EXPECT_EQ(small_cache.num_free_blocks(), 1);
    ASSERT_EQ(scheduler._waiting.size(), 1);
    EXPECT_EQ(scheduler._waiting.front(), request.request_id);
    EXPECT_EQ(scheduler._requests.at(request.request_id).num_computed_tokens,
              0);

    small_cache.free_request(blocker);

    expect_output(scheduler, scheduler.schedule(), {{1, 1}});
    EXPECT_TRUE(scheduler._waiting.empty());
    EXPECT_EQ(small_cache.request_blocks(request).value().size(), 2);
    EXPECT_EQ(small_cache.num_free_blocks(), 0);
}

TEST_F(SchedulerTest, PreemptsTailAndDefersWaitingUntilNextStep) {
    // Three usable blocks plus padding.
    kv_cache::KVCacheManager small_cache{cache_spec, backend, 4};
    scheduler::Scheduler scheduler{
        small_cache, {6, 3, 4, small_cache.max_cache_tokens()}};
    const auto first = make_request(1, 5);
    const auto tail = make_request(2, 8);
    ASSERT_TRUE(seed_running(scheduler, small_cache, first, 4));
    ASSERT_TRUE(seed_running(scheduler, small_cache, tail, 7));
    ASSERT_TRUE(scheduler.add_request(make_request(3, 1)));

    expect_output(scheduler, scheduler.schedule(), {{1, 1}});
    EXPECT_EQ(small_cache.request_blocks(first).value().size(), 2);
    EXPECT_FALSE(small_cache.request_blocks(tail).has_value());
    EXPECT_EQ(small_cache.num_free_blocks(), 1);
    ASSERT_EQ(scheduler._running.size(), 1);
    ASSERT_EQ(scheduler._waiting.size(), 2);
    EXPECT_EQ(scheduler._waiting.front(), tail.request_id);
    const auto &preempted = scheduler._requests.at(tail.request_id);
    EXPECT_EQ(preempted.num_computed_tokens, 0);
    EXPECT_EQ(preempted.token_ids, tail.token_ids);
    EXPECT_EQ(scheduler._waiting.back(), 3);
}

TEST_F(SchedulerTest, SelfPreemptionPreservesPreviouslyScheduledRequests) {
    // Two usable blocks plus padding.
    kv_cache::KVCacheManager small_cache{cache_spec, backend, 3};
    scheduler::Scheduler scheduler{
        small_cache, {6, 2, 4, small_cache.max_cache_tokens()}};
    const auto first = make_request(1, 4);
    const auto second = make_request(2, 5);
    ASSERT_TRUE(seed_running(scheduler, small_cache, first, 3));
    ASSERT_TRUE(seed_running(scheduler, small_cache, second, 4));

    expect_output(scheduler, scheduler.schedule(), {{1, 1}});
    EXPECT_TRUE(small_cache.request_blocks(first).has_value());
    EXPECT_FALSE(small_cache.request_blocks(second).has_value());
    EXPECT_EQ(small_cache.num_free_blocks(), 1);
    ASSERT_EQ(scheduler._running.size(), 1);
    ASSERT_EQ(scheduler._waiting.size(), 1);
    EXPECT_EQ(scheduler._waiting.front(), second.request_id);
    EXPECT_EQ(scheduler._requests.at(second.request_id).num_computed_tokens, 0);
}

TEST_F(SchedulerTest, SkipsRunningRequestsWithoutPendingTokens) {
    scheduler::Scheduler scheduler{
        cache, {6, 2, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(1, 3), 3));
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(2, 4), 3));

    expect_output(scheduler, scheduler.schedule(), {{2, 1}});
}

TEST_F(SchedulerTest, UpdateRejectsMismatchedSampleCountsWithoutMutation) {
    scheduler::Scheduler scheduler{
        cache, {6, 2, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(scheduler.add_request(make_request(1, 3)));
    ASSERT_TRUE(scheduler.add_request(make_request(2, 2)));
    const auto output = scheduler.schedule();
    ASSERT_EQ(output.scheduled_requests.size(), 2);

    for (const model::SamplerOutput &sample_output :
         {model::SamplerOutput{{101}}, model::SamplerOutput{{101, 202, 303}}}) {
        SCOPED_TRACE(sample_output.sampled_tokens.size());
        EXPECT_THROW(scheduler.update_from_model_output(sample_output, output),
                     std::runtime_error);

        ASSERT_EQ(scheduler._running.size(), 2);
        EXPECT_TRUE(scheduler._waiting.empty());
        EXPECT_EQ(cache.num_free_blocks(), 2);
        for (size_t i = 0; i < output.scheduled_requests.size(); ++i) {
            const auto &scheduled = output.scheduled_requests[i];
            const auto &request = scheduler._requests.at(scheduled.request_id);
            EXPECT_EQ(request.num_computed_tokens, 0);
            EXPECT_EQ(request.status, scheduler::RequestStatus::RUNNING);
            EXPECT_EQ(scheduler._running[i], scheduled.request_id);
            const auto blocks = cache.request_blocks(request);
            ASSERT_TRUE(blocks.has_value());
            EXPECT_EQ(
                std::vector<kv_cache::BlockID>(blocks->begin(), blocks->end()),
                scheduled.block_ids);
        }
        EXPECT_EQ(scheduler._requests.at(1).token_ids,
                  (std::vector<kv_cache::TokenID>{1, 1, 1}));
        EXPECT_EQ(scheduler._requests.at(2).token_ids,
                  (std::vector<kv_cache::TokenID>{2, 2}));
    }
}

TEST_F(SchedulerTest, UpdateAdvancesPartialPrefillWithoutAppendingSample) {
    scheduler::Scheduler scheduler{
        cache, {4, 1, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(scheduler.add_request(make_request(1, 7)));
    const auto output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 4}});

    scheduler.update_from_model_output(model::SamplerOutput{{101}}, output);

    const auto &request = scheduler._requests.at(1);
    EXPECT_EQ(request.num_computed_tokens, 4);
    EXPECT_EQ(request.token_ids, std::vector<kv_cache::TokenID>(7, 1));
    EXPECT_EQ(request.num_prompt_tokens, 7);
    EXPECT_EQ(request.status, scheduler::RequestStatus::RUNNING);
}

TEST_F(SchedulerTest, UpdateCompletesPrefillAndAdvancesDecode) {
    scheduler::Scheduler scheduler{
        cache, {4, 1, 4, cache.max_cache_tokens()}};
    const scheduler::Request input{.request_id = 1,
                                   .token_ids = {11, 12, 13, 14, 15, 16, 17},
                                   .num_prompt_tokens = 7};
    ASSERT_TRUE(scheduler.add_request(input));
    auto output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 4}});
    EXPECT_EQ(output.scheduled_requests.at(0).scheduled_start_position, 0);
    EXPECT_EQ(output.scheduled_requests.at(0).scheduled_token_ids,
              (std::vector<kv_cache::TokenID>{11, 12, 13, 14}));
    scheduler.update_from_model_output(model::SamplerOutput{{101}}, output);

    output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 3}});
    EXPECT_EQ(output.scheduled_requests.at(0).scheduled_start_position, 4);
    EXPECT_EQ(output.scheduled_requests.at(0).scheduled_token_ids,
              (std::vector<kv_cache::TokenID>{15, 16, 17}));

    scheduler.update_from_model_output(model::SamplerOutput{{202}}, output);

    auto expected_tokens = input.token_ids;
    expected_tokens.push_back(202);
    const auto &prefilled = scheduler._requests.at(input.request_id);
    EXPECT_EQ(prefilled.num_computed_tokens, 7);
    EXPECT_EQ(prefilled.token_ids, expected_tokens);
    EXPECT_EQ(prefilled.num_prompt_tokens, 7);
    EXPECT_EQ(prefilled.status, scheduler::RequestStatus::RUNNING);

    output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 1}});
    EXPECT_EQ(output.scheduled_requests.at(0).scheduled_start_position, 7);
    EXPECT_EQ(output.scheduled_requests.at(0).scheduled_token_ids,
              (std::vector<kv_cache::TokenID>{202}));
    scheduler.update_from_model_output(model::SamplerOutput{{303}}, output);

    expected_tokens.push_back(303);
    const auto &decoded = scheduler._requests.at(input.request_id);
    EXPECT_EQ(decoded.num_computed_tokens, 8);
    EXPECT_EQ(decoded.token_ids, expected_tokens);
    EXPECT_EQ(decoded.num_prompt_tokens, 7);
    EXPECT_EQ(decoded.status, scheduler::RequestStatus::RUNNING);
}

TEST_F(SchedulerTest, UpdateKeepsSamplesAlignedInMixedBatch) {
    scheduler::Scheduler scheduler{
        cache, {6, 2, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(scheduler.add_request(make_request(1, 7)));
    ASSERT_TRUE(scheduler.add_request(make_request(2, 2)));
    ASSERT_TRUE(scheduler.add_request(make_request(3, 1)));
    const auto output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 4}, {2, 2}});

    scheduler.update_from_model_output(model::SamplerOutput{{101, 202}}, output);

    const auto &first = scheduler._requests.at(1);
    EXPECT_EQ(first.num_computed_tokens, 4);
    EXPECT_EQ(first.token_ids, std::vector<kv_cache::TokenID>(7, 1));
    EXPECT_EQ(first.status, scheduler::RequestStatus::RUNNING);
    const auto &second = scheduler._requests.at(2);
    EXPECT_EQ(second.num_computed_tokens, 2);
    EXPECT_EQ(second.token_ids, (std::vector<kv_cache::TokenID>{2, 2, 202}));
    EXPECT_EQ(second.status, scheduler::RequestStatus::RUNNING);
    ASSERT_EQ(scheduler._waiting.size(), 1);
    EXPECT_EQ(scheduler._waiting.front(), 3);
    const auto &waiting = scheduler._requests.at(3);
    EXPECT_EQ(waiting.num_computed_tokens, 0);
    EXPECT_EQ(waiting.token_ids, (std::vector<kv_cache::TokenID>{3}));
    EXPECT_EQ(waiting.status, scheduler::RequestStatus::WAITING);
}

TEST_F(SchedulerTest, UpdatePublishesOnlyFullyComputedCacheBlocks) {
    scheduler::Scheduler scheduler{
        cache, {4, 1, 4, cache.max_cache_tokens()}};
    ASSERT_TRUE(scheduler.add_request(make_request(1, 3)));
    auto output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 3}});

    scheduler.update_from_model_output(model::SamplerOutput{{101}}, output);

    // The sampled token fills the token list's block, but has no KV yet.
    const auto &request = scheduler._requests.at(1);
    ASSERT_EQ(request.token_ids.size(), 4);
    EXPECT_EQ(request.num_computed_tokens, 3);
    scheduler::Request probe{.request_id = 2,
                             .token_ids = {1, 1, 1, 101, 9},
                             .num_prompt_tokens = 5};
    EXPECT_EQ(cache.reuse_cached_blocks(probe), 0);
    cache.free_request(probe);

    output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 1}});
    scheduler.update_from_model_output(model::SamplerOutput{{202}}, output);

    EXPECT_EQ(scheduler._requests.at(1).num_computed_tokens, 4);
    EXPECT_EQ(cache.reuse_cached_blocks(probe), 4);
    const auto blocks = cache.request_blocks(probe);
    ASSERT_TRUE(blocks.has_value());
    EXPECT_EQ(std::vector<kv_cache::BlockID>(blocks->begin(), blocks->end()),
              output.scheduled_requests.at(0).block_ids);
    cache.free_request(probe);
}

TEST_F(SchedulerTest, UpdateFinishesAtCapacityAndReleasesRequest) {
    scheduler::Scheduler scheduler{
        cache, {16, 1, 16, cache.max_cache_tokens()}};
    const auto input = make_request(1, 14);
    ASSERT_TRUE(scheduler.add_request(input));
    auto output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 14}});

    scheduler.update_from_model_output(model::SamplerOutput{{101}}, output);

    const auto &request = scheduler._requests.at(input.request_id);
    EXPECT_EQ(request.num_computed_tokens, 14);
    auto expected_tokens = input.token_ids;
    expected_tokens.push_back(101);
    EXPECT_EQ(request.token_ids, expected_tokens);
    EXPECT_EQ(request.num_prompt_tokens, input.num_prompt_tokens);
    EXPECT_EQ(request.status, scheduler::RequestStatus::RUNNING);
    ASSERT_EQ(scheduler._running.size(), 1);
    EXPECT_EQ(scheduler._running.front(), input.request_id);
    EXPECT_TRUE(cache.request_blocks(input).has_value());
    EXPECT_EQ(cache.num_free_blocks(), 0);

    output = scheduler.schedule();
    expect_output(scheduler, output, {{1, 1}});
    scheduler.update_from_model_output(model::SamplerOutput{{202}}, output);

    EXPECT_FALSE(scheduler._requests.contains(input.request_id));
    EXPECT_TRUE(scheduler._running.empty());
    EXPECT_TRUE(scheduler._waiting.empty());
    EXPECT_FALSE(cache.request_blocks(input).has_value());
    EXPECT_EQ(cache.num_free_blocks(), 4);
}

} // namespace
