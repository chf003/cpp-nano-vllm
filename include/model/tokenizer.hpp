#pragma once

#include "kv_cache/kv_block.hpp"
#include "rust/cxx.h"
#include "tokenizer_bridge/src/lib.rs.h"
#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace model {

class HFTokenizer {
  public:
    explicit HFTokenizer(const std::filesystem::path &tokenizer_path)
        : tokenizer(hf::load_tokenizer(tokenizer_path.string())) {}

    std::vector<kv_cache::TokenID> encode(std::string_view text,
                                        bool add_special_tokens) const {
        const auto ids = tokenizer->encode(
            rust::Str(text.data(), text.size()), add_special_tokens);
        return std::vector<kv_cache::TokenID>(ids.begin(), ids.end());
    }

    std::string decode(std::span<const kv_cache::TokenID> ids,
                       bool skip_special_tokens) const {
        const auto text = tokenizer->decode(
            rust::Slice<const kv_cache::TokenID>(ids.data(), ids.size()),
            skip_special_tokens);
        return std::string(text);
    }

    std::size_t vocab_size() const { return tokenizer->vocab_size(); }

  private:
    ::rust::Box<hf::HFTokenizer> tokenizer;
};

} // namespace model
