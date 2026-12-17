#pragma once

#include "mini_infer/config.h"
#include "mini_infer/kernels.h"
#include "mini_infer/memory.h"
#include "mini_infer/mmap_file.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mini_infer {

struct LayerWeightsFP32 {
    const float* attn_norm = nullptr; // [dim]
    const float* wq        = nullptr; // [dim, dim]
    const float* wk        = nullptr; // [kv_dim, dim]
    const float* wv        = nullptr; // [kv_dim, dim]
    const float* wo        = nullptr; // [dim, dim]
    const float* ffn_norm  = nullptr; // [dim]
    const float* w_gate    = nullptr; // [hidden_dim, dim]
    const float* w_up      = nullptr; // [hidden_dim, dim]
    const float* w_down    = nullptr; // [dim, hidden_dim]
};

struct LayerWeightsQ8 {
    QuantizedMatrixQ8 wq;
    QuantizedMatrixQ8 wk;
    QuantizedMatrixQ8 wv;
    QuantizedMatrixQ8 wo;
    QuantizedMatrixQ8 w_gate;
    QuantizedMatrixQ8 w_up;
    QuantizedMatrixQ8 w_down;
};

/**
 * Llama / Qwen2-style decoder-only Transformer engine.
 * Supports zero-copy MMap loading from .minf, runtime INT8 Q8_0 quantization,
 * zero-heap-allocation decode via ArenaAllocator, and PagedAttention KV cache.
 */
class LlamaModel {
public:
    static std::unique_ptr<LlamaModel> load_from_minf(
        const std::string& path,
        BackendType backend = BackendType::AVX2_FP32,
        bool build_int8 = true);

    static std::unique_ptr<LlamaModel> create_synthetic(
        const ModelConfig& cfg,
        uint32_t seed = 42,
        BackendType backend = BackendType::AVX2_FP32,
        bool build_int8 = true);

    void set_backend(BackendType backend);
    BackendType backend() const noexcept { return backend_; }
    bool has_int8_weights() const noexcept { return has_q8_; }
    void build_int8_weights();

    const ModelConfig& config() const noexcept { return cfg_; }
    const Tokenizer& tokenizer() const noexcept { return tokenizer_; }

    /**
     * Runs a single autoregressive decode step for `seq_id` at position `pos`.
     * Appends one slot to PagedKVCacheManager and writes output logits to `logits_out[vocab_size]`.
     */
    bool forward_token(
        int32_t seq_id,
        int32_t token,
        int32_t pos,
        PagedKVCacheManager& kv_cache,
        float* logits_out);

    /**
     * Runs a batched prefill over `tokens` starting at `start_pos` for `seq_id`.
     * Uses batched GEMM for linear projections and computes logits for the final token.
     */
    bool forward_prefill(
        int32_t seq_id,
        const std::vector<int32_t>& tokens,
        int32_t start_pos,
        PagedKVCacheManager& kv_cache,
        float* logits_out);

    std::size_t weight_fp32_bytes() const noexcept;
    std::size_t weight_int8_bytes() const noexcept;
    std::size_t arena_peak_bytes() const noexcept { return arena_.peak_bytes(); }

private:
    explicit LlamaModel(const ModelConfig& cfg, BackendType backend);
    void init_arena(int32_t max_batch_tokens = 256);
    void bind_fp32_pointers(const float* base_weights, bool tie_embeddings);

    void linear_vec(float* y, const float* w_fp32, const QuantizedMatrixQ8* w_q8,
                    const float* x, int32_t out_dim, int32_t in_dim);
    void linear_mat(float* C, const float* A, const float* w_fp32, const QuantizedMatrixQ8* w_q8,
                    int32_t M, int32_t N, int32_t K);

    ModelConfig cfg_;
    BackendType backend_ = BackendType::AVX2_FP32;
    bool tie_embeddings_ = false;
    bool has_q8_         = false;

    MMapFile mmap_file_;
    AlignedPtr<float> owned_fp32_weights_;
    std::size_t total_fp32_floats_ = 0;

    const float* token_embedding_ = nullptr;
    const float* final_norm_      = nullptr;
    const float* lm_head_         = nullptr;
    std::vector<LayerWeightsFP32> layers_fp32_;

    std::vector<LayerWeightsQ8> layers_q8_;
    QuantizedMatrixQ8 lm_head_q8_;

    Tokenizer tokenizer_;
    ArenaAllocator arena_;
};

} // namespace mini_infer
