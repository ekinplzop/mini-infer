#include "mini_infer/tokenizer.h"
#include "unicode_tables.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <queue>
#include <tuple>

namespace mini_infer {

namespace {

using namespace unicode_detail;

inline bool is_ascii_str(const std::string& s) {
    for (unsigned char c : s) {
        if (c >= 0x80) return false;
    }
    return true;
}

inline char ascii_lower(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') {
        return static_cast<char>(cp + ('a' - 'A'));
    }
    return (cp < 128) ? static_cast<char>(cp) : '\0';
}

bool in_ranges(uint32_t cp, const CodepointRange* ranges, std::size_t n) {
    std::size_t lo = 0;
    std::size_t hi = n;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (cp < ranges[mid].lo) {
            hi = mid;
        } else if (cp > ranges[mid].hi) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

inline bool is_unicode_letter(uint32_t cp) {
    if (cp < 128) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    return in_ranges(cp, kLetterRanges, sizeof(kLetterRanges) / sizeof(kLetterRanges[0]));
}

inline bool is_unicode_number(uint32_t cp) {
    if (cp < 128) {
        return cp >= '0' && cp <= '9';
    }
    return in_ranges(cp, kNumberRanges, sizeof(kNumberRanges) / sizeof(kNumberRanges[0]));
}

inline bool is_unicode_whitespace(uint32_t cp) {
    if (cp < 128) {
        return cp == ' ' || (cp >= '\t' && cp <= '\r');
    }
    for (uint32_t w : kWhitespaceCodepoints) {
        if (cp == w) return true;
        if (cp < w) return false;
    }
    return false;
}

inline bool is_qwen_other(uint32_t cp) {
    return !is_unicode_whitespace(cp) && !is_unicode_letter(cp) && !is_unicode_number(cp);
}

uint8_t unicode_ccc(uint32_t cp) {
    if (cp < 0x0300u) return 0;
    constexpr std::size_t n = sizeof(kCccTable) / sizeof(kCccTable[0]);
    std::size_t lo = 0, hi = n;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (cp < kCccTable[mid].cp) {
            hi = mid;
        } else if (cp > kCccTable[mid].cp) {
            lo = mid + 1;
        } else {
            return kCccTable[mid].ccc;
        }
    }
    return 0;
}

const DecompEntry* find_decomp(uint32_t cp) {
    constexpr std::size_t n = sizeof(kDecompTable) / sizeof(kDecompTable[0]);
    std::size_t lo = 0, hi = n;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (cp < kDecompTable[mid].cp) {
            hi = mid;
        } else if (cp > kDecompTable[mid].cp) {
            lo = mid + 1;
        } else {
            return &kDecompTable[mid];
        }
    }
    return nullptr;
}

uint32_t find_comp(uint32_t a, uint32_t b) {
    // Hangul algorithmic composition (UAX #15)
    constexpr uint32_t SBase = 0xAC00u;
    constexpr uint32_t LBase = 0x1100u, LCount = 19u;
    constexpr uint32_t VBase = 0x1161u, VCount = 21u;
    constexpr uint32_t TBase = 0x11A7u, TCount = 28u;
    constexpr uint32_t NCount = VCount * TCount;
    constexpr uint32_t SCount = LCount * NCount;

    if (a >= LBase && a < LBase + LCount && b >= VBase && b < VBase + VCount) {
        const uint32_t l_idx = a - LBase;
        const uint32_t v_idx = b - VBase;
        return SBase + (l_idx * VCount + v_idx) * TCount;
    }
    if (a >= SBase && a < SBase + SCount && ((a - SBase) % TCount) == 0 &&
        b > TBase && b < TBase + TCount) {
        return a + (b - TBase);
    }

    const uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    constexpr std::size_t n = sizeof(kCompTable) / sizeof(kCompTable[0]);
    std::size_t lo = 0, hi = n;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (key < kCompTable[mid].key) {
            hi = mid;
        } else if (key > kCompTable[mid].key) {
            lo = mid + 1;
        } else {
            return kCompTable[mid].composed;
        }
    }
    return 0;
}

void decompose_cp(uint32_t cp, std::vector<uint32_t>& out) {
    constexpr uint32_t SBase = 0xAC00u;
    constexpr uint32_t LBase = 0x1100u;
    constexpr uint32_t VBase = 0x1161u, VCount = 21u;
    constexpr uint32_t TBase = 0x11A7u, TCount = 28u;
    constexpr uint32_t NCount = VCount * TCount;
    constexpr uint32_t SCount = 19u * NCount;

    if (cp >= SBase && cp < SBase + SCount) {
        const uint32_t s_idx = cp - SBase;
        const uint32_t l = LBase + s_idx / NCount;
        const uint32_t v = VBase + (s_idx % NCount) / TCount;
        const uint32_t t = s_idx % TCount;
        out.push_back(l);
        out.push_back(v);
        if (t > 0) {
            out.push_back(TBase + t);
        }
        return;
    }

    if (const DecompEntry* e = find_decomp(cp)) {
        decompose_cp(e->d0, out);
        if (e->d1 != 0) {
            decompose_cp(e->d1, out);
        }
        return;
    }
    out.push_back(cp);
}

void normalize_nfc(std::vector<uint32_t>& cps) {
    if (cps.empty()) return;

    // 1. Canonical Decomposition
    std::vector<uint32_t> decomp;
    decomp.reserve(cps.size() + 16);
    for (uint32_t cp : cps) {
        decompose_cp(cp, decomp);
    }

    // 2. Canonical Ordering Algorithm (stable insertion sort over ccc > 0 runs)
    const std::size_t n = decomp.size();
    std::size_t i = 0;
    while (i < n) {
        if (unicode_ccc(decomp[i]) == 0) {
            ++i;
            continue;
        }
        std::size_t j = i + 1;
        while (j < n && unicode_ccc(decomp[j]) > 0) {
            ++j;
        }
        for (std::size_t k = i + 1; k < j; ++k) {
            const uint32_t val = decomp[k];
            const uint8_t c_val = unicode_ccc(val);
            std::size_t m = k;
            while (m > i && unicode_ccc(decomp[m - 1]) > c_val) {
                decomp[m] = decomp[m - 1];
                --m;
            }
            decomp[m] = val;
        }
        i = j;
    }

    // 3. Canonical Composition
    std::vector<uint32_t> out;
    out.reserve(decomp.size());
    int32_t starter_idx = -1;
    uint8_t last_ccc = 0;

    for (uint32_t cp : decomp) {
        const uint8_t c = unicode_ccc(cp);
        if (starter_idx >= 0 && (last_ccc == 0 || last_ccc < c)) {
            const uint32_t comp = find_comp(out[static_cast<std::size_t>(starter_idx)], cp);
            if (comp != 0) {
                out[static_cast<std::size_t>(starter_idx)] = comp;
                continue;
            }
        }
        out.push_back(cp);
        if (c == 0) {
            starter_idx = static_cast<int32_t>(out.size()) - 1;
            last_ccc = 0;
        } else {
            last_ccc = c;
        }
    }

    cps.swap(out);
}

std::vector<uint32_t> decode_utf8(const std::string& s) {
    std::vector<uint32_t> cps;
    cps.reserve(s.size());
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            cps.push_back(b0);
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0) == 0x80 && b0 >= 0xC2) {
                cps.push_back(((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu));
                i += 2;
            } else {
                cps.push_back(0xFFFDu);
                i += 1;
            }
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            const bool valid_b1 = (b1 & 0xC0) == 0x80 &&
                !(b0 == 0xE0 && b1 < 0xA0) && !(b0 == 0xED && b1 >= 0xA0);
            if (valid_b1 && (b2 & 0xC0) == 0x80) {
                cps.push_back(((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu));
                i += 3;
            } else {
                cps.push_back(0xFFFDu);
                i += 1;
            }
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            const bool valid_b1 = (b1 & 0xC0) == 0x80 &&
                !(b0 == 0xF0 && b1 < 0x90) && !(b0 == 0xF4 && b1 >= 0x90) && b0 <= 0xF4;
            if (valid_b1 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                cps.push_back(((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu));
                i += 4;
            } else {
                cps.push_back(0xFFFDu);
                i += 1;
            }
        } else {
            cps.push_back(0xFFFDu);
            i += 1;
        }
    }
    return cps;
}

void encode_utf8_cp(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::array<uint32_t, 256> build_gpt2_byte_to_cp() {
    std::array<uint32_t, 256> map{};
    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        if (direct[b]) {
            map[b] = static_cast<uint32_t>(b);
        } else {
            map[b] = next_cp++;
        }
    }
    return map;
}

std::size_t match_bpe_piece(const uint32_t* cps, std::size_t n, std::size_t i, TokenizerProfile profile) {
    // 7-branch regex pre-tokenizer:
    //   QWEN2 : (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    //   LLAMA3: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+

    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (cps[i] == '\'') {
        if (i + 1 < n) {
            const char c1 = ascii_lower(cps[i + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                return i + 2;
            }
            if (i + 2 < n) {
                const char c2 = ascii_lower(cps[i + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    return i + 3;
                }
            }
        }
    }

    // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
    if (is_unicode_letter(cps[i])) {
        std::size_t j = i + 1;
        while (j < n && is_unicode_letter(cps[j])) ++j;
        return j;
    }
    if (cps[i] != '\r' && cps[i] != '\n' && !is_unicode_number(cps[i]) &&
        i + 1 < n && is_unicode_letter(cps[i + 1])) {
        std::size_t j = i + 2;
        while (j < n && is_unicode_letter(cps[j])) ++j;
        return j;
    }

    // Branch 3: \p{N} (QWEN2) or \p{N}{1,3} (LLAMA3)
    if (is_unicode_number(cps[i])) {
        if (profile == TokenizerProfile::LLAMA3) {
            std::size_t j = i + 1;
            const std::size_t lim = std::min(n, i + 3);
            while (j < lim && is_unicode_number(cps[j])) ++j;
            return j;
        }
        return i + 1;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
    if (is_qwen_other(cps[i])) {
        std::size_t j = i + 1;
        while (j < n && is_qwen_other(cps[j])) ++j;
        while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
        return j;
    }
    if (cps[i] == ' ' && i + 1 < n && is_qwen_other(cps[i + 1])) {
        std::size_t j = i + 2;
        while (j < n && is_qwen_other(cps[j])) ++j;
        while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
        return j;
    }

    // Whitespace branches (5, 6, 7)
    if (is_unicode_whitespace(cps[i])) {
        std::size_t ws_end = i + 1;
        while (ws_end < n && is_unicode_whitespace(cps[ws_end])) ++ws_end;

        // Branch 5: \s*[\r\n]+
        std::size_t last_rn = n;
        for (std::size_t k = ws_end; k > i; --k) {
            if (cps[k - 1] == '\r' || cps[k - 1] == '\n') {
                last_rn = k;
                break;
            }
        }
        if (last_rn != n) {
            return last_rn;
        }

        // Branch 6: \s+(?!\S)
        if (ws_end == n) {
            return ws_end;
        }
        if (ws_end - 1 > i) {
            return ws_end - 1;
        }

        // Branch 7: \s+
        return ws_end;
    }

    return i + 1;
}

} // namespace

Tokenizer::Tokenizer(int32_t vocab_size) : vocab_size_(vocab_size) {}

void Tokenizer::load_vocab(std::vector<std::string> tokens) {
    id_to_token_ = std::move(tokens);
    vocab_size_ = static_cast<int32_t>(id_to_token_.size());
    bpe_loaded_ = false;
    id_to_raw_bytes_.clear();
    special_tokens_.clear();
    is_special_id_.assign(vocab_size_, false);
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
    eos_token_ids_.clear();
    merge_ranks_.clear();
    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size());
    for (int32_t i = 0; i < vocab_size_; ++i) {
        token_to_id_[id_to_token_[i]] = i;
    }
}

void Tokenizer::load_bpe(
    std::vector<std::string> vocab,
    std::vector<std::string> merges,
    std::vector<std::pair<std::string, int32_t>> special_tokens,
    TokenizerProfile profile) {
    profile_ = profile;
    id_to_token_ = std::move(vocab);
    vocab_size_ = static_cast<int32_t>(id_to_token_.size());

    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size());
    for (int32_t i = 0; i < vocab_size_; ++i) {
        token_to_id_[id_to_token_[i]] = i;
    }

    is_special_id_.assign(vocab_size_, false);
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
    special_tokens_ = std::move(special_tokens);
    eos_token_ids_.clear();

    for (const auto& sp : special_tokens_) {
        if (!sp.first.empty()) {
            special_first_byte_[static_cast<uint8_t>(sp.first[0])] = true;
        }
        if (sp.second >= 0 && sp.second < vocab_size_) {
            is_special_id_[sp.second] = true;
            if (sp.second >= static_cast<int32_t>(id_to_token_.size()) || id_to_token_[sp.second].empty()) {
                id_to_token_[sp.second] = sp.first;
            }
            token_to_id_[sp.first] = sp.second;
        }
        if (sp.first == "<|im_end|>" || sp.first == "<|endoftext|>" ||
            sp.first == "<|eot_id|>" || sp.first == "<|end_of_text|>" ||
            sp.first == "<|eom_id|>") {
            eos_token_ids_.push_back(sp.second);
        }
    }

    std::sort(
        special_tokens_.begin(),
        special_tokens_.end(),
        [](const auto& a, const auto& b) {
            if (a.first.size() != b.first.size()) {
                return a.first.size() > b.first.size();
            }
            return a.second < b.second;
        });

    // Build GPT-2 byte <-> Unicode map & precompute raw UTF-8 byte decoding table
    const auto b2cp = build_gpt2_byte_to_cp();
    std::unordered_map<uint32_t, uint8_t> cp2b;
    cp2b.reserve(256);
    for (int b = 0; b < 256; ++b) {
        cp2b[b2cp[b]] = static_cast<uint8_t>(b);
        std::string utf8_sym;
        encode_utf8_cp(b2cp[b], utf8_sym);
        auto it = token_to_id_.find(utf8_sym);
        byte_to_token_id_[b] = (it != token_to_id_.end()) ? it->second : 0;
    }

    id_to_raw_bytes_.resize(vocab_size_);
    for (int32_t id = 0; id < vocab_size_; ++id) {
        if (is_special_id_[id]) {
            id_to_raw_bytes_[id] = id_to_token_[id];
            continue;
        }
        const auto cps = decode_utf8(id_to_token_[id]);
        std::string raw;
        raw.reserve(cps.size());
        bool all_mapped = true;
        for (uint32_t cp : cps) {
            auto it = cp2b.find(cp);
            if (it != cp2b.end()) {
                raw.push_back(static_cast<char>(it->second));
            } else {
                all_mapped = false;
                break;
            }
        }
        id_to_raw_bytes_[id] = all_mapped ? std::move(raw) : id_to_token_[id];
    }

    // Parse BPE merges
    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2);
    for (int32_t rank = 0; rank < static_cast<int32_t>(merges.size()); ++rank) {
        const std::string& m = merges[rank];
        const std::size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        const std::string left = m.substr(0, sp);
        const std::string right = m.substr(sp + 1);
        auto it_l = token_to_id_.find(left);
        auto it_r = token_to_id_.find(right);
        auto it_m = token_to_id_.find(left + right);
        if (it_l != token_to_id_.end() && it_r != token_to_id_.end() && it_m != token_to_id_.end()) {
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_l->second)) << 32)
                               | static_cast<uint64_t>(static_cast<uint32_t>(it_r->second));
            merge_ranks_.emplace(key, MergeRule{rank, it_m->second});
        }
    }

    bpe_loaded_ = true;
}

int32_t Tokenizer::special_token_id(const std::string& token) const {
    for (const auto& sp : special_tokens_) {
        if (sp.first == token) {
            return sp.second;
        }
    }
    auto it = token_to_id_.find(token);
    return (it != token_to_id_.end()) ? it->second : -1;
}

bool Tokenizer::is_eos_token(int32_t token_id) const noexcept {
    if (token_id < 0) return false;
    for (int32_t eid : eos_token_ids_) {
        if (token_id == eid) return true;
    }
    return false;
}

void Tokenizer::bpe_encode_piece(const uint8_t* bytes, std::size_t len, std::vector<int32_t>& out_ids) const {
    if (len == 0) return;
    if (len == 1) {
        out_ids.push_back(byte_to_token_id_[bytes[0]]);
        return;
    }

    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        bool    alive;
    };
    std::vector<Node> nodes(len);
    for (std::size_t k = 0; k < len; ++k) {
        nodes[k] = Node{
            byte_to_token_id_[bytes[k]],
            (k == 0) ? -1 : static_cast<int32_t>(k - 1),
            (k + 1 == len) ? -1 : static_cast<int32_t>(k + 1),
            true};
    }

    // Min-heap ordered by (rank, left_pos, right_pos, merged_id, exp_l_id, exp_r_id)
    using HeapItem = std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t>;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;

    auto push_pair = [&](int32_t l_idx, int32_t r_idx) {
        if (l_idx < 0 || r_idx < 0) return;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(nodes[l_idx].id)) << 32)
                           | static_cast<uint64_t>(static_cast<uint32_t>(nodes[r_idx].id));
        auto it = merge_ranks_.find(key);
        if (it != merge_ranks_.end()) {
            pq.emplace(it->second.rank, l_idx, r_idx, it->second.merged_id, nodes[l_idx].id, nodes[r_idx].id);
        }
    };

    for (std::size_t k = 0; k + 1 < len; ++k) {
        push_pair(static_cast<int32_t>(k), static_cast<int32_t>(k + 1));
    }

    while (!pq.empty()) {
        const auto [rank, l_idx, r_idx, merged_id, exp_l, exp_r] = pq.top();
        pq.pop();
        (void)rank;

        if (!nodes[l_idx].alive || !nodes[r_idx].alive) continue;
        if (nodes[l_idx].next != r_idx) continue;
        if (nodes[l_idx].id != exp_l || nodes[r_idx].id != exp_r) continue;

        nodes[l_idx].id = merged_id;
        nodes[r_idx].alive = false;
        const int32_t next_idx = nodes[r_idx].next;
        nodes[l_idx].next = next_idx;
        if (next_idx >= 0) {
            nodes[next_idx].prev = l_idx;
        }

        push_pair(nodes[l_idx].prev, l_idx);
        push_pair(l_idx, next_idx);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (nodes[cur].alive) {
            out_ids.push_back(nodes[cur].id);
        }
    }
}

void Tokenizer::encode_plain_segment(const std::string& seg, std::vector<int32_t>& out_ids) const {
    if (seg.empty()) return;

    std::vector<uint32_t> cps;
    if (is_ascii_str(seg)) {
        cps.resize(seg.size());
        for (std::size_t i = 0; i < seg.size(); ++i) {
            cps[i] = static_cast<uint8_t>(seg[i]);
        }
    } else {
        cps = decode_utf8(seg);
        if (profile_ == TokenizerProfile::QWEN2) {
            normalize_nfc(cps);
        }
    }

    const std::size_t n = cps.size();
    std::size_t i = 0;
    std::string piece_utf8;
    while (i < n) {
        const std::size_t j = match_bpe_piece(cps.data(), n, i, profile_);
        piece_utf8.clear();
        for (std::size_t k = i; k < j; ++k) {
            encode_utf8_cp(cps[k], piece_utf8);
        }
        bpe_encode_piece(
            reinterpret_cast<const uint8_t*>(piece_utf8.data()),
            piece_utf8.size(),
            out_ids);
        i = j;
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    if (text.empty()) {
        return ids;
    }

    if (bpe_loaded_) {
        // Stage 1: Priority split on special / added tokens (normalized=false)
        std::size_t pos = 0;
        std::size_t seg_start = 0;
        const std::size_t n = text.size();

        while (pos < n) {
            bool matched = false;
            if (special_first_byte_[static_cast<uint8_t>(text[pos])]) {
                for (const auto& sp : special_tokens_) {
                    const std::size_t slen = sp.first.size();
                    if (slen <= n - pos && text.compare(pos, slen, sp.first) == 0) {
                        if (pos > seg_start) {
                            encode_plain_segment(text.substr(seg_start, pos - seg_start), ids);
                        }
                        ids.push_back(sp.second);
                        pos += slen;
                        seg_start = pos;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                pos += 1;
            }
        }
        if (n > seg_start) {
            encode_plain_segment(text.substr(seg_start, n - seg_start), ids);
        }
        return ids;
    }

    if (!id_to_token_.empty()) {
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
    if (bpe_loaded_) {
        return id_to_raw_bytes_[token_id];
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

std::string StreamingDecoder::push(int32_t token_id) {
    pending_ += tokenizer_.decode(token_id);

    std::string out;
    std::size_t pos = 0;
    const std::size_t n = pending_.size();

    while (pos < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[pos]);
        if (b0 < 0x80) {
            out.push_back(static_cast<char>(b0));
            pos += 1;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (pos + 2 > n) break; // incomplete trailing 2-byte char
            const uint8_t b1 = static_cast<uint8_t>(pending_[pos + 1]);
            if ((b1 & 0xC0) == 0x80) {
                out.append(pending_, pos, 2);
                pos += 2;
            } else {
                out += "\xEF\xBF\xBD";
                pos += 1;
            }
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (pos + 1 >= n) break; // need at least 2nd byte
            const uint8_t b1 = static_cast<uint8_t>(pending_[pos + 1]);
            const bool valid_b1 = (b1 & 0xC0) == 0x80 &&
                !(b0 == 0xE0 && b1 < 0xA0) && !(b0 == 0xED && b1 >= 0xA0);
            if (!valid_b1) {
                out += "\xEF\xBF\xBD";
                pos += 1;
                continue;
            }
            if (pos + 3 > n) break; // incomplete trailing 3-byte char
            const uint8_t b2 = static_cast<uint8_t>(pending_[pos + 2]);
            if ((b2 & 0xC0) == 0x80) {
                out.append(pending_, pos, 3);
                pos += 3;
            } else {
                out += "\xEF\xBF\xBD";
                pos += 1;
            }
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (pos + 1 >= n) break;
            const uint8_t b1 = static_cast<uint8_t>(pending_[pos + 1]);
            const bool valid_b1 = (b1 & 0xC0) == 0x80 &&
                !(b0 == 0xF0 && b1 < 0x90) && !(b0 == 0xF4 && b1 >= 0x90);
            if (!valid_b1) {
                out += "\xEF\xBF\xBD";
                pos += 1;
                continue;
            }
            if (pos + 2 >= n) break;
            const uint8_t b2 = static_cast<uint8_t>(pending_[pos + 2]);
            if ((b2 & 0xC0) != 0x80) {
                out += "\xEF\xBF\xBD";
                pos += 1;
                continue;
            }
            if (pos + 4 > n) break; // incomplete trailing 4-byte char
            const uint8_t b3 = static_cast<uint8_t>(pending_[pos + 3]);
            if ((b3 & 0xC0) == 0x80) {
                out.append(pending_, pos, 4);
                pos += 4;
            } else {
                out += "\xEF\xBF\xBD";
                pos += 1;
            }
        } else {
            out += "\xEF\xBF\xBD";
            pos += 1;
        }
    }

    pending_.erase(0, pos);
    return out;
}

std::string StreamingDecoder::flush() {
    if (pending_.empty()) return "";
    std::string out;
    // Any leftover bytes are incomplete UTF-8 sequences
    for (std::size_t i = 0; i < pending_.size(); ++i) {
        out += "\xEF\xBF\xBD";
    }
    pending_.clear();
    return out;
}

} // namespace mini_infer
