#pragma once

#include "mini_infer/config.h"
#include "mini_infer/kernels.h"
#include "mini_infer/memory.h"
#include "mini_infer/minf_format.h"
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
    const float* bq        = nullptr; // [dim] (optional, e.g. Qwen2)
    const float* bk        = nullptr; // [kv_dim] (optional, e.g. Qwen2)
    const float* bv        = nullptr; // [kv_dim] (optional, e.g. Qwen2)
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

struct LayerWeightsQ4 {
    QuantizedMatrixQ4 wq;
    QuantizedMatrixQ4 wk;
    QuantizedMatrixQ4 wv;
    QuantizedMatrixQ4 wo;
    QuantizedMatrixQ4 w_gate;
    QuantizedMatrixQ4 w_up;
    QuantizedMatrixQ4 w_down;
};

struct TensorInspectInfo {
    std::string          name;
    MinfDType            dtype = MinfDType::FP32;
    std::vector<int64_t> shape;
    uint64_t             offset         = 0;
    uint64_t             nbytes         = 0;
    uint32_t             crc32_header   = 0;
    uint32_t             crc32_computed = 0;
    bool                 aligned_64     = false;
    bool                 crc_ok         = false;
};

struct MinfInspectReport {
    MinfHeader                     header{};
    std::size_t                    file_size_bytes = 0;
    uint64_t                       payload_end_bytes = 0;
    std::vector<TensorInspectInfo> tensors;
    bool                           all_valid = false;
};

/**
 * Llama / Qwen2-style decoder-only Transformer engine.
 * Supports zero-copy MMap loading from .minf v1/v2, QKV biases,
 * precomputed RoPE tables, runtime INT8 Q8_0 quantization,
 * zero-heap-allocation decode via ArenaAllocator, and PagedAttention KV cache.
 */
class LlamaModel {
public:
    static MinfInspectReport inspect_minf_v2(const std::string& path);

    static std::unique_ptr<LlamaModel> load_from_minf(
        const std::string& path,
        BackendType backend = BackendType::AVX2_FP32,
        bool build_int8 = false);

    static std::unique_ptr<LlamaModel> create_synthetic(
        const ModelConfig& cfg,
        uint32_t seed = 42,
        BackendType backend = BackendType::AVX2_FP32,
        bool build_int8 = true);

    void set_backend(BackendType backend);
    BackendType backend() const noexcept { return backend_; }
    bool has_int8_weights() const noexcept { return has_q8_; }
    bool has_q4_weights() const noexcept { return has_q4_; }
    bool is_q8_only() const noexcept { return q8_only_; }
    bool is_q4_only() const noexcept { return q4_only_; }
    void build_int8_weights();
    void build_q4_weights();

    const ModelConfig& config() const noexcept { return cfg_; }
    const Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    const RopeScalingConfig& rope_scaling() const noexcept { return rope_scaling_; }
    void set_rope_scaling(const RopeScalingConfig& rs);

    /**
     * Computes inverse RoPE frequencies in double precision, supporting both standard
     * RoPE and Llama-3 piecewise wavelength scaling (HuggingFace _compute_llama3_parameters).
     */
    static std::vector<double> compute_rope_inv_freq(
        int32_t head_dim,
        float rope_theta,
        const RopeScalingConfig& rs);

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
     * Runs one autoregressive decode step across B active sequences in parallel.
     * Linear projections (Q/K/V, O, Gate/Up/Down, lm_head) execute as single Batched GEMMs
     * so model weights are read once per step across the whole batch.
     * `logits_out`: [B, vocab_size]
     */
    bool forward_batch_decode(
        const std::vector<int32_t>& seq_ids,
        const std::vector<int32_t>& tokens,
        const std::vector<int32_t>& positions,
        PagedKVCacheManager& kv_cache,
        float* logits_out);

    /**
     * Runs a batched prefill over `tokens` starting at `start_pos` for `seq_id`.
     * Uses batched GEMM for linear projections and computes logits for the final token.
     * If `dump_dir` is non-empty, writes embedding.bin, layer_XX.bin, final_norm.bin, and logits.bin.
     */
    bool forward_prefill(
        int32_t seq_id,
        const std::vector<int32_t>& tokens,
        int32_t start_pos,
        PagedKVCacheManager& kv_cache,
        float* logits_out,
        const std::string& dump_dir = "");

    /**
     * Runs prefill over a raw slice [tokens, tokens + num_tokens) starting at `start_pos`.
     * Allows scheduling-level chunked prefill to skip expensive lm_head projection on non-final chunks.
     */
    bool forward_prefill_slice(
        int32_t seq_id,
        const int32_t* tokens,
        int32_t num_tokens,
        int32_t start_pos,
        PagedKVCacheManager& kv_cache,
        float* logits_out,
        bool compute_logits = true);

    std::size_t weight_fp32_bytes() const noexcept;
    std::size_t weight_int8_bytes() const noexcept;
    std::size_t weight_q4_bytes() const noexcept;
    std::size_t arena_peak_bytes() const noexcept { return arena_.peak_bytes(); }
    std::size_t arena_capacity_bytes() const noexcept { return arena_.capacity_bytes(); }

    static constexpr int32_t kPrefillChunkSize = 256;

private:
    explicit LlamaModel(const ModelConfig& cfg, BackendType backend);
    void init_arena(int32_t max_batch_tokens = kPrefillChunkSize);
    void init_rope_cache();
    void bind_fp32_pointers(const float* base_weights, bool tie_embeddings);

    bool forward_prefill_chunk(
        int32_t seq_id,
        const int32_t* tokens,
        int32_t chunk_len,
        int32_t start_pos,
        PagedKVCacheManager& kv_cache,
        float* logits_out,
        bool compute_logits,
        const std::string& dump_dir,
        bool append_dump);

    void linear_vec(float* y, const float* w_fp32, const QuantizedMatrixQ8* w_q8,
                    const float* x, int32_t out_dim, int32_t in_dim,
                    const QuantizedMatrixQ4* w_q4 = nullptr);
    void linear_mat(float* C, const float* A, const float* w_fp32, const QuantizedMatrixQ8* w_q8,
                    int32_t M, int32_t N, int32_t K,
                    const QuantizedMatrixQ4* w_q4 = nullptr);

    ModelConfig cfg_;
    RopeScalingConfig rope_scaling_{};
    BackendType backend_ = BackendType::AVX2_FP32;
    bool tie_embeddings_ = false;
    bool has_q8_         = false;
    bool q8_only_        = false;
    bool has_q4_         = false;
    bool q4_only_        = false;
    bool embed_is_q4_    = false;
    bool lm_head_is_q4_  = false;

    MMapFile mmap_file_;
    AlignedPtr<float> owned_fp32_weights_;
    std::size_t total_fp32_floats_ = 0;

    const float* token_embedding_ = nullptr;
    const float* final_norm_      = nullptr;
    const float* lm_head_         = nullptr;
    std::vector<LayerWeightsFP32> layers_fp32_;

    QuantizedMatrixQ8 embed_tokens_q8_;
    std::vector<LayerWeightsQ8> layers_q8_;
    QuantizedMatrixQ8 lm_head_q8_;

    QuantizedMatrixQ4 embed_tokens_q4_;
    std::vector<LayerWeightsQ4> layers_q4_;
    QuantizedMatrixQ4 lm_head_q4_;

    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    Tokenizer tokenizer_;
    ArenaAllocator arena_;
};

} // namespace mini_infer
