#include "compute/dtype.hpp"
#include "gtest/gtest.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

TEST(DType, BytesToDTypeSpan) {
    std::vector<uint32_t> vec = std::vector<uint32_t>{1, 16, 256};
    // as bytes
    auto bytes = std::as_bytes(std::span{vec});
    EXPECT_EQ(bytes[0], std::byte{1});
    EXPECT_EQ(bytes[4], std::byte{16});

    auto int32span = compute::as_span<compute::DType::Int32>(bytes);
    auto uint8span = compute::as_span<compute::DType::Uint8>(bytes);
    auto expected_int32_vec = std::vector<int32_t>{1, 16, 256};
    auto expected_uint8_vec =
        std::vector<uint8_t>{1, 0, 0, 0, 16, 0, 0, 0, 0, 1, 0, 0};
    EXPECT_TRUE(std::ranges::equal(int32span, std::span{expected_int32_vec}));
    EXPECT_TRUE(std::ranges::equal(uint8span, std::span{expected_uint8_vec}));
}
