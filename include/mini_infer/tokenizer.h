#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mini_infer {

class Tokenizer {
public:
    explicit Tokenizer(int32_t vocab_size = 512);

    void load_vocab(std::vector<std::string> tokens);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(int32_t token_id) const;
    std::string decode_sequence(const std::vector<int32_t>& token_ids) const;

    int32_t vocab_size() const noexcept { return vocab_size_; }
    bool has_custom_vocab() const noexcept { return !id_to_token_.empty(); }

private:
    int32_t vocab_size_ = 512;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
};

} // namespace mini_infer
