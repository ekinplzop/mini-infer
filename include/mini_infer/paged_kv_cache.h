#pragma once

#include "mini_infer/config.h"
#include "mini_infer/memory.h"
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace mini_infer {

struct SequenceKVTable {
    std::vector<int32_t> block_ids;
    int32_t seq_len = 0;
};

struct KVTelemetry {
    int32_t total_blocks                   = 0;
    int32_t free_blocks                    = 0;
    int32_t used_blocks                    = 0;
    int32_t active_sequences               = 0;
    int32_t cow_copies                     = 0;
    std::size_t allocated_bytes            = 0;
    std::size_t active_bytes               = 0; // physical_active_bytes (never > allocated_bytes)
    std::size_t physical_used_slots        = 0;
    std::size_t physical_active_bytes      = 0;
    double physical_utilization            = 0.0; // physical_active_bytes / allocated_bytes (always <= 1.0)
    std::size_t logical_tokens             = 0;
    std::size_t logical_active_bytes       = 0;
    int32_t logical_blocks_without_sharing = 0;
    int32_t prefix_sharing_saved_blocks    = 0;
    std::size_t prefix_sharing_saved_bytes = 0;
    std::size_t contiguous_worst_case_bytes = 0;
    double memory_utilization              = 0.0; // alias of physical_utilization (always <= 1.0)
};

/**
 * PagedAttention KV Cache Manager.
 * Manages a pre-allocated physical block pool of layout:
 *   [num_blocks, n_layers, 2 (K=0, V=1), block_size, n_kv_heads, head_dim]
 * Supports:
 *   - On-demand physical block allocation (eliminating external fragmentation)
 *   - Reference-counted Prefix Sharing + Copy-on-Write (fork_sequence)
 *   - Direct GQA PagedAttention decode over non-contiguous physical blocks
 */
class PagedKVCacheManager {
public:
    PagedKVCacheManager(const ModelConfig& cfg, int32_t num_blocks);

    bool has_sequence(int32_t seq_id) const;
    bool can_allocate_blocks(int32_t num_needed) const noexcept;
    int32_t blocks_needed_for_next_token(int32_t seq_id) const;

    bool allocate_sequence(int32_t seq_id);
    bool fork_sequence(int32_t src_seq_id, int32_t dst_seq_id);
    void free_sequence(int32_t seq_id);

    /**
     * Ensures a writable physical slot exists at `seq_len` (performs CoW if the tail block
     * has ref_count > 1, or allocates a new physical block if at a block boundary),
     * increments `seq_len` by 1, and returns the assigned physical block ID and offset.
     */
    bool append_token_slot(int32_t seq_id, int32_t& out_phys_block, int32_t& out_offset);

    void write_kv(int32_t layer, int32_t phys_block, int32_t offset, const float* k, const float* v);

    float* k_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset);
    const float* k_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) const;
    float* v_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset);
    const float* v_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) const;

    const SequenceKVTable& get_table(int32_t seq_id) const;
    int32_t seq_len(int32_t seq_id) const;
    int32_t block_ref_count(int32_t phys_block) const;

    int32_t total_blocks() const noexcept { return num_blocks_; }
    int32_t free_blocks() const noexcept { return static_cast<int32_t>(free_list_.size()); }
    int32_t block_size() const noexcept { return block_size_; }
    int32_t cow_copy_count() const noexcept { return cow_copies_; }
    std::size_t bytes_per_block() const noexcept { return block_stride_floats() * sizeof(float); }
    std::size_t bytes_per_token() const noexcept {
        return static_cast<std::size_t>(n_layers_) * 2 * kv_dim_ * sizeof(float);
    }

    KVTelemetry telemetry() const;

    /**
     * Computes GQA scaled dot-product attention directly over the sequence's
     * non-contiguous physical KV blocks for the token at current seq_len.
     * `q`: [n_heads * head_dim]
     * `out`: [n_heads * head_dim]
     */
    void paged_attention_decode(
        int32_t seq_id,
        int32_t layer,
        const float* q,
        float* out,
        bool use_avx2 = true,
        ArenaAllocator* scratch = nullptr,
        int32_t attend_len = -1) const;

    /**
     * Computes GQA PagedAttention decode across a batch of B sequences in parallel over (b, h).
     * `Q`:   [B, n_heads * head_dim]
     * `Out`: [B, n_heads * head_dim]
     */
    void paged_attention_batch_decode(
        const std::vector<int32_t>& seq_ids,
        int32_t layer,
        const float* Q,
        float* Out,
        bool use_avx2 = true,
        ArenaAllocator* scratch = nullptr) const;

private:
    void compute_head_attention(
        const SequenceKVTable& tbl,
        int32_t layer,
        int32_t head,
        int32_t len,
        const float* qh,
        float* scores_buf,
        float* oh,
        bool use_avx2) const;
    int32_t alloc_physical_block();
    void    release_physical_block(int32_t phys_block);
    std::size_t block_stride_floats() const noexcept;
    std::size_t layer_stride_floats() const noexcept;

    ModelConfig cfg_;
    int32_t num_blocks_  = 0;
    int32_t block_size_  = 16;
    int32_t n_layers_    = 0;
    int32_t n_kv_heads_  = 0;
    int32_t head_dim_    = 0;
    int32_t kv_dim_      = 0;
    int32_t cow_copies_  = 0;

    AlignedPtr<float> pool_;
    std::vector<int32_t> free_list_;
    std::vector<int32_t> ref_counts_;
    std::unordered_map<int32_t, SequenceKVTable> seq_tables_;
};

/**
 * Dense contiguous reference attention for unit-test verification.
 * `k_cache`: [seq_len, n_kv_heads, head_dim]
 * `v_cache`: [seq_len, n_kv_heads, head_dim]
 */
void dense_attention_reference(
    float* out,
    const float* q,
    const float* k_cache,
    const float* v_cache,
    int32_t seq_len,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim);

} // namespace mini_infer
