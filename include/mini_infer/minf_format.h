#pragma once

#include "mini_infer/config.h"
#include <cstdint>

namespace mini_infer {

constexpr uint32_t kMinfMagic = 0x464E494D; // 'MINF' little-endian
constexpr uint32_t kMinfVersion = 1;

/**
 * Fixed 64-byte header for .minf model files.
 * Layout after header:
 *   1. Optional vocabulary section: [vocab_size] x uint32 byte lengths + UTF-8 bytes
 *      (padded to 64-byte alignment)
 *   2. Weights in FP32 order:
 *      - token_embedding: [vocab_size, dim]
 *      - per layer l in [0, n_layers):
 *          attn_norm: [dim]
 *          wq:        [n_heads * head_dim, dim]
 *          wk:        [n_kv_heads * head_dim, dim]
 *          wv:        [n_kv_heads * head_dim, dim]
 *          wo:        [dim, n_heads * head_dim]
 *          ffn_norm:  [dim]
 *          w_gate:    [hidden_dim, dim]
 *          w_up:      [hidden_dim, dim]
 *          w_down:    [dim, hidden_dim]
 *      - final_norm: [dim]
 *      - lm_head:    [vocab_size, dim] (only stored if tie_word_embeddings == 0)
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
    uint32_t tie_word_embeddings; // 1 = lm_head aliases token_embedding
    uint32_t has_vocab;           // 1 = vocab table precedes weights
    uint32_t flags;               // reserved (0)
    uint32_t reserved;            // reserved (0)
};
#pragma pack(pop)

static_assert(sizeof(MinfHeader) == 64, "MinfHeader must be exactly 64 bytes");

} // namespace mini_infer
