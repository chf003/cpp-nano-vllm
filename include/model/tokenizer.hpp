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

struct ChatMessage {
    std::string role;
    std::string content;

    ::hf::ChatMessage to_rust_chat_message() const {
        return ::hf::ChatMessage{role, content};
    }
};

class HFTokenizer {
  public:
    explicit HFTokenizer(const std::filesystem::path &tokenizer_path)
        : tokenizer(hf::load_tokenizer(tokenizer_path.string())) {}

    std::vector<kv_cache::TokenID>
    encode(std::string_view text, bool add_special_tokens = false) const {
        const auto ids = tokenizer->encode(rust::Str(text.data(), text.size()),
                                           add_special_tokens);
        return std::vector<kv_cache::TokenID>(ids.begin(), ids.end());
    }

    std::string decode(std::span<const kv_cache::TokenID> ids,
                       bool skip_special_tokens = true) const {
        const auto text = tokenizer->decode(
            rust::Slice<const kv_cache::TokenID>(ids.data(), ids.size()),
            skip_special_tokens);
        return std::string(text);
    }

    std::string apply_chat_template(std::span<const ChatMessage> &messages,
                                    bool add_generation_prompt,
                                    bool enable_thinking) const {
        // map ChatMessage to ::hf::ChatMessage
        std::vector<hf::ChatMessage> hf_messages;
        hf_messages.reserve(messages.size());
        for (const auto &message : messages) {
            hf_messages.push_back(message.to_rust_chat_message());
        }

        ::rust::String result = tokenizer->apply_chat_template(
            ::rust::Slice<const hf::ChatMessage>(hf_messages.data(),
                                                 hf_messages.size()),
            add_generation_prompt, enable_thinking);

        return std::string(result.data(), result.size());
    }

    std::size_t vocab_size() const { return tokenizer->vocab_size(); }

    kv_cache::TokenID eos_token_id() const { return tokenizer->eos_token_id(); }

  private:
    ::rust::Box<hf::HFTokenizer> tokenizer;
};

} // namespace model
