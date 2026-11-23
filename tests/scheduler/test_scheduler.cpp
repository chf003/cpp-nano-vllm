#include "compute/cpu_backend.hpp"
#include "kv_cache/kv_cache.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler.hpp"
#include "gtest/gtest.h"
#include <algorithm>
#include <initializer_list>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace {

class SchedulerTest : public ::testing::Test {
  protected:
    compute::CPUBackend backend{compute::BackendSpec{}};
    kv_cache::KVCacheSpec cache_spec{1, 4, 1, 1, compute::DType::Float32};
    kv_cache::KVCacheManager cache{cache_spec, backend, 4};

    scheduler::Request make_request(
        scheduler::RequestID id, size_t num_tokens,
        scheduler::RequestStatus status = scheduler::RequestStatus::WAITING) {
        return {.request_id = id,
                .token_ids = std::vector<kv_cache::TokenID>(num_tokens, id),
                .num_prompt_tokens = num_tokens,
                .status = status};
    }

    // Prepare existing progress without depending on the unfinished update
    // path.
    bool seed_running(scheduler::Scheduler &scheduler,
                      kv_cache::KVCacheManager &manager,
                      scheduler::Request request, size_t num_computed_tokens) {
        request.num_computed_tokens = num_computed_tokens;
        request.status = scheduler::RequestStatus::RUNNING;
        if (!manager.reserve(request, num_computed_tokens)) {
            return false;
        }
        scheduler._running.push_back(
            std::make_shared<scheduler::Request>(std::move(request)));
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
        for (const auto &request : output.scheduled_requests) {
            EXPECT_EQ(request.request->request_id, expected_request->first);
            EXPECT_EQ(request.num_scheduled_tokens, expected_request->second);
            EXPECT_GT(request.num_scheduled_tokens, 0);
            EXPECT_TRUE(request_ids.insert(request.request->request_id).second);
            total += request.num_scheduled_tokens;
            ++expected_request;
        }
        EXPECT_EQ(output.total_scheduled_tokens, total);
        EXPECT_LE(total, scheduler._spec.max_num_batch_tokens);
    }
};

TEST_F(SchedulerTest, RejectsInvalidRequestsWithoutAllocatingBlocks) {
    scheduler::Scheduler scheduler{cache, {6, 2, 4}};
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
    scheduler::Scheduler scheduler{cache, {6, 2, 4}};
    ASSERT_TRUE(scheduler.add_request(make_request(1, 9)));
    ASSERT_TRUE(scheduler.add_request(make_request(2, 3)));

    const auto output = scheduler.schedule();

    expect_output(scheduler, output, {{1, 4}, {2, 2}});
    EXPECT_EQ(output.scheduled_requests.at(0).block_ids.size(), 1);
    EXPECT_EQ(output.scheduled_requests.at(1).block_ids.size(), 1);
    EXPECT_EQ(cache.num_free_blocks(), 2);
}

TEST_F(SchedulerTest, RespectsRunningTokenBudgetAndChunkLimit) {
    scheduler::Scheduler scheduler{cache, {6, 2, 4}};
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(1, 13), 4));
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(2, 7), 4));

    const auto output = scheduler.schedule();

    expect_output(scheduler, output, {{1, 4}, {2, 2}});
    EXPECT_EQ(output.scheduled_requests.at(0).block_ids.size(), 2);
    EXPECT_EQ(output.scheduled_requests.at(1).block_ids.size(), 2);
    EXPECT_EQ(cache.num_free_blocks(), 0);
}

TEST_F(SchedulerTest, SchedulesRunningRequestsBeforeWaitingExactlyOnce) {
    scheduler::Scheduler scheduler{cache, {2, 3, 4}};
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(1, 4), 3));
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(2, 4), 3));
    const auto waiting = make_request(3, 1);
    ASSERT_TRUE(scheduler.add_request(waiting));

    expect_output(scheduler, scheduler.schedule(), {{1, 1}, {2, 1}});
    EXPECT_FALSE(cache.request_blocks(waiting).has_value());
    ASSERT_EQ(scheduler._waiting.size(), 1);
    EXPECT_EQ(scheduler._waiting.front()->request_id, 3);
}

TEST_F(SchedulerTest, RespectsRunningRequestLimit) {
    scheduler::Scheduler scheduler{cache, {6, 2, 4}};
    ASSERT_TRUE(scheduler.add_request(make_request(1, 1)));
    ASSERT_TRUE(scheduler.add_request(make_request(2, 1)));
    ASSERT_TRUE(scheduler.add_request(make_request(3, 1)));

    expect_output(scheduler, scheduler.schedule(), {{1, 1}, {2, 1}});
    EXPECT_EQ(scheduler._running.size(), 2);
    ASSERT_EQ(scheduler._waiting.size(), 1);
    EXPECT_EQ(scheduler._waiting.front()->request_id, 3);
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

    scheduler::Scheduler scheduler{cache, {6, 2, 4}};
    auto request = make_request(1, 10);
    std::fill_n(request.token_ids.begin(), 8, 9);
    ASSERT_TRUE(scheduler.add_request(request));

    const auto output = scheduler.schedule();

    expect_output(scheduler, output, {{1, 2}});
    const auto &block_ids = output.scheduled_requests.at(0).block_ids;
    ASSERT_EQ(block_ids.size(), 3);
    EXPECT_EQ(block_ids[0], cached_ids[0]);
    EXPECT_EQ(block_ids[1], cached_ids[1]);
    EXPECT_EQ(scheduler._running.front()->num_computed_tokens, 8);
    EXPECT_EQ(cache.num_free_blocks(), 1);
}

TEST_F(SchedulerTest, RollsBackFailedWaitingAllocationAndRetries) {
    kv_cache::KVCacheManager small_cache{cache_spec, backend, 2};
    auto source = make_request(9, 4);
    ASSERT_TRUE(small_cache.reserve(source, 4));
    source.num_computed_tokens = 4;
    small_cache.cache_computed_blocks(source);
    small_cache.free_request(source);
    const auto blocker = make_request(8, 4);
    ASSERT_TRUE(small_cache.reserve(blocker, 4));

    scheduler::Scheduler scheduler{small_cache, {4, 2, 4}};
    auto request = make_request(1, 5);
    std::fill_n(request.token_ids.begin(), 4, 9);
    ASSERT_TRUE(scheduler.add_request(request));

    expect_output(scheduler, scheduler.schedule(), {});
    EXPECT_FALSE(small_cache.request_blocks(request).has_value());
    EXPECT_EQ(small_cache.num_free_blocks(), 1);
    ASSERT_EQ(scheduler._waiting.size(), 1);
    EXPECT_EQ(scheduler._waiting.front()->num_computed_tokens, 0);

    small_cache.free_request(blocker);

    expect_output(scheduler, scheduler.schedule(), {{1, 1}});
    EXPECT_TRUE(scheduler._waiting.empty());
    EXPECT_EQ(small_cache.request_blocks(request).value().size(), 2);
    EXPECT_EQ(small_cache.num_free_blocks(), 0);
}

TEST_F(SchedulerTest, PreemptsTailAndDefersWaitingUntilNextStep) {
    kv_cache::KVCacheManager small_cache{cache_spec, backend, 3};
    scheduler::Scheduler scheduler{small_cache, {6, 3, 4}};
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
    EXPECT_EQ(scheduler._waiting.front()->request_id, 2);
    EXPECT_EQ(scheduler._waiting.front()->num_computed_tokens, 0);
    EXPECT_EQ(scheduler._waiting.front()->token_ids, tail.token_ids);
    EXPECT_EQ(scheduler._waiting.back()->request_id, 3);
}

TEST_F(SchedulerTest, SelfPreemptionPreservesPreviouslyScheduledRequests) {
    kv_cache::KVCacheManager small_cache{cache_spec, backend, 2};
    scheduler::Scheduler scheduler{small_cache, {6, 2, 4}};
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
    EXPECT_EQ(scheduler._waiting.front()->request_id, 2);
    EXPECT_EQ(scheduler._waiting.front()->num_computed_tokens, 0);
}

TEST_F(SchedulerTest, SkipsRunningRequestsWithoutPendingTokens) {
    scheduler::Scheduler scheduler{cache, {6, 2, 4}};
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(1, 3), 3));
    ASSERT_TRUE(seed_running(scheduler, cache, make_request(2, 4), 3));

    expect_output(scheduler, scheduler.schedule(), {{2, 1}});
}

} // namespace
