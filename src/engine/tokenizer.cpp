#include "mini_infer/tokenizer.h"

#include <algorithm>
#include <sstream>

namespace mini_infer {

Tokenizer::Tokenizer(int32_t vocab_size) : vocab_size_(vocab_size) {}

void Tokenizer::load_vocab(std::vector<std::string> tokens) {
    id_to_token_ = std::move(tokens);
    vocab_size_ = static_cast<int32_t>(id_to_token_.size());
    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size());
    for (int32_t i = 0; i < vocab_size_; ++i) {
        token_to_id_[id_to_token_[i]] = i;
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    if (text.empty()) {
        return ids;
    }
    if (!id_to_token_.empty()) {
        // Greedy longest-match BPE/vocab fallback over loaded token table
        std::size_t pos = 0;
        while (pos < text.size()) {
            int32_t best_id = static_cast<uint8_t>(text[pos]) % vocab_size_;
            std::size_t best_len = 1;
            const std::size_t max_check = std::min<std::size_t>(16, text.size() - pos);
            for (std::size_t len = max_check; len >= 1; --len) {
                auto it = token_to_id_.find(text.substr(pos, len));
                if (it != token_to_id_.end()) {
                    best_id = it->second;
                    best_len = len;
                    break;
                }
            }
            ids.push_back(best_id);
            pos += best_len;
        }
        return ids;
    }

    // Byte-level fallback for synthetic/vocab-less models
    ids.reserve(text.size());
    for (unsigned char ch : text) {
        ids.push_back(static_cast<int32_t>(ch) % vocab_size_);
    }
    return ids;
}

std::string Tokenizer::decode(int32_t token_id) const {
    if (token_id < 0 || token_id >= vocab_size_) {
        return "";
    }
    if (!id_to_token_.empty()) {
        return id_to_token_[token_id];
    }
    if (token_id >= 32 && token_id < 127) {
        return std::string(1, static_cast<char>(token_id));
    }
    return "<t:" + std::to_string(token_id) + ">";
}

std::string Tokenizer::decode_sequence(const std::vector<int32_t>& token_ids) const {
    std::string out;
    for (int32_t id : token_ids) {
        out += decode(id);
    }
    return out;
}

} // namespace mini_infer
