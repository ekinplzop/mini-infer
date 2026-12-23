#pragma once

#include "mini_infer/config.h"
#include <array>
#include <cstddef>
#include <cstdint>

namespace mini_infer {

constexpr uint32_t kMinfMagic     = 0x464E494D; // 'MINF' little-endian
constexpr uint32_t kMinfVersion   = 1;          // v1 legacy sequential layout
constexpr uint32_t kMinfVersionV2 = 2;          // v2 explicit tensor directory layout

constexpr uint32_t kMinfFlagHasQKVBias      = 1u << 0;
constexpr uint32_t kMinfFlagHasTokenizerV2  = 1u << 1;
constexpr uint32_t kMinfFlagLlama3Rope      = 1u << 2;
constexpr uint32_t kMinfFlagLlama3Tokenizer = 1u << 3;

enum class MinfDType : uint32_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    Q8_0 = 3,
    U8   = 4,
    Q4_0 = 5,
};

/**
 * Fixed 64-byte header for .minf model files (v1 and v2).
 *
 * v1 layout: optional vocab table -> weights in fixed order.
 * v2 layout:
 *   1. MinfHeader (64 bytes, version = 2, tensor_count = N)
 *   2. MinfTensorEntry[N] (N * 128 bytes)
 *   3. Zero padding to 64-byte alignment
 *   4. Tensor payloads, each starting at a 64-byte aligned `offset` with IEEE CRC32.
 */
#pragma pack(push, 1)
struct MinfHeader {
    uint32_t magic;
    uint32_t version;
    int32_t  dim;
    int32_t  hidden_dim;
    int32_t  n_layers;
    int32_t  n_heads;
    int32_t  n_kv_heads;
    int32_t  vocab_size;
    int32_t  max_seq_len;
    float    rms_norm_eps;
    float    rope_theta;
    uint32_t quant_mode;          // 0 = FP32
    uint32_t tie_word_embeddings; // 1 = lm_head aliases embed_tokens
    uint32_t has_vocab;           // 1 = vocab present (v1 table or v2 tokenizer blobs)
    uint32_t flags;               // bitmask of kMinfFlag*
    uint32_t tensor_count;        // 0 in v1; N entries in v2 directory
};

struct MinfTensorEntry {
    char     name[64];
    uint32_t dtype;
    uint32_t ndim;
    int64_t  shape[4];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t crc32;
    uint32_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(MinfHeader) == 64, "MinfHeader must be exactly 64 bytes");
static_assert(sizeof(MinfTensorEntry) == 128, "MinfTensorEntry must be exactly 128 bytes");

namespace detail {

constexpr std::array<std::array<uint32_t, 256>, 8> make_crc32_slice_tables() noexcept {
    std::array<std::array<uint32_t, 256>, 8> tbl{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
        }
        tbl[0][i] = c;
    }
    for (std::size_t k = 1; k < 8; ++k) {
        for (uint32_t i = 0; i < 256; ++i) {
            const uint32_t prev = tbl[k - 1][i];
            tbl[k][i] = (prev >> 8) ^ tbl[0][prev & 0xFFu];
        }
    }
    return tbl;
}

inline constexpr std::array<std::array<uint32_t, 256>, 8> kCrc32SliceTables = make_crc32_slice_tables();
inline constexpr const std::array<uint32_t, 256>& kCrc32Table = kCrc32SliceTables[0];

} // namespace detail

inline uint32_t compute_crc32(const uint8_t* data, std::size_t len) noexcept {
    const auto& T = detail::kCrc32SliceTables;
    uint32_t crc = 0xFFFFFFFFu;
    std::size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        const uint32_t lo =
            static_cast<uint32_t>(data[i]) |
            (static_cast<uint32_t>(data[i + 1]) << 8) |
            (static_cast<uint32_t>(data[i + 2]) << 16) |
            (static_cast<uint32_t>(data[i + 3]) << 24);
        const uint32_t d0 = crc ^ lo;
        crc = T[7][d0 & 0xFFu]
            ^ T[6][(d0 >> 8) & 0xFFu]
            ^ T[5][(d0 >> 16) & 0xFFu]
            ^ T[4][(d0 >> 24) & 0xFFu]
            ^ T[3][data[i + 4]]
            ^ T[2][data[i + 5]]
            ^ T[1][data[i + 6]]
            ^ T[0][data[i + 7]];
    }
    for (; i < len; ++i) {
        crc = T[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

} // namespace mini_infer
