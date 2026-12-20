#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mini_infer {

enum class TokenizerProfile : uint8_t {
    QWEN2  = 0,
    LLAMA3 = 1,
};

class Tokenizer {
public:
    explicit Tokenizer(int32_t vocab_size = 512);

    // Legacy v1 / vocab-only loader (kept for backward compatibility)
    void load_vocab(std::vector<std::string> tokens);

    // Full Phase 4/9 Byte-Level BPE loader (vocab + merges + special tokens + profile)
    void load_bpe(
        std::vector<std::string> vocab,
        std::vector<std::string> merges,
        std::vector<std::pair<std::string, int32_t>> special_tokens,
        TokenizerProfile profile = TokenizerProfile::QWEN2);

    void set_profile(TokenizerProfile profile) noexcept { profile_ = profile; }
    TokenizerProfile profile() const noexcept { return profile_; }

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(int32_t token_id) const;
    std::string decode_sequence(const std::vector<int32_t>& token_ids) const;

    int32_t vocab_size() const noexcept { return vocab_size_; }
    bool has_custom_vocab() const noexcept { return !id_to_token_.empty(); }
    bool is_bpe_loaded() const noexcept { return bpe_loaded_; }

    int32_t special_token_id(const std::string& token) const;
    bool is_eos_token(int32_t token_id) const noexcept;

private:
    struct MergeRule {
        int32_t rank;
        int32_t merged_id;
    };

    void encode_plain_segment(const std::string& seg, std::vector<int32_t>& out_ids) const;
    void bpe_encode_piece(const uint8_t* bytes, std::size_t len, std::vector<int32_t>& out_ids) const;

    int32_t vocab_size_ = 512;
    bool    bpe_loaded_ = false;
    TokenizerProfile profile_ = TokenizerProfile::QWEN2;

    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_raw_bytes_;
    std::unordered_map<std::string, int32_t> token_to_id_;

    // Sorted by descending token byte length for leftmost-longest priority matching
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::vector<bool> is_special_id_;
    bool special_first_byte_[256]{};
    std::vector<int32_t> eos_token_ids_;

    int32_t byte_to_token_id_[256]{};
    std::unordered_map<uint64_t, MergeRule> merge_ranks_;
};

/**
 * Buffers partial UTF-8 byte sequences across token boundaries so streamed
 * multi-byte CJK / 4-byte Emoji characters never emit replacement glyphs mid-character.
 */
class StreamingDecoder {
public:
    explicit StreamingDecoder(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {}

    std::string push(int32_t token_id);
    std::string flush();
    void reset() noexcept { pending_.clear(); }

private:
    const Tokenizer& tokenizer_;
    std::string pending_;
};

} // namespace mini_infer
