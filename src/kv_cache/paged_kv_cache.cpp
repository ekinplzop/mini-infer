#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <stdexcept>

namespace mini_infer {

namespace {

inline float dot_fp32_avx2(const float* a, const float* b, int32_t n) {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 low  = _mm256_castps256_ps128(acc);
    __m128 high = _mm256_extractf128_ps(acc, 1);
    low = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(low);
    __m128 sums = _mm_add_ps(low, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    float sum = _mm_cvtss_f32(sums);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void fmadd_vec_avx2(float* dst, const float* src, float alpha, int32_t n) {
    const __m256 va = _mm256_set1_ps(alpha);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vs, va, vd));
    }
    for (; i < n; ++i) {
        dst[i] += src[i] * alpha;
    }
}

} // namespace

PagedKVCacheManager::PagedKVCacheManager(const ModelConfig& cfg, int32_t num_blocks)
    : cfg_(cfg),
      num_blocks_(num_blocks),
      block_size_(cfg.kv_block_size),
      n_layers_(cfg.n_layers),
      n_kv_heads_(cfg.n_kv_heads),
      head_dim_(cfg.head_dim()),
      kv_dim_(cfg.kv_dim()) {
    if (num_blocks <= 0 || block_size_ <= 0) {
        throw std::invalid_argument("PagedKVCacheManager: invalid num_blocks or block_size");
    }
    const std::size_t total_floats = static_cast<std::size_t>(num_blocks_) * block_stride_floats();
    pool_ = make_aligned_array<float>(total_floats);
    std::memset(pool_.get(), 0, total_floats * sizeof(float));

    ref_counts_.assign(num_blocks_, 0);
    free_list_.reserve(num_blocks_);
    for (int32_t b = num_blocks_ - 1; b >= 0; --b) {
        free_list_.push_back(b);
    }
}

std::size_t PagedKVCacheManager::layer_stride_floats() const noexcept {
    return static_cast<std::size_t>(2) * block_size_ * kv_dim_;
}

std::size_t PagedKVCacheManager::block_stride_floats() const noexcept {
    return static_cast<std::size_t>(n_layers_) * layer_stride_floats();
}

bool PagedKVCacheManager::has_sequence(int32_t seq_id) const {
    return seq_tables_.find(seq_id) != seq_tables_.end();
}

bool PagedKVCacheManager::can_allocate_blocks(int32_t num_needed) const noexcept {
    return static_cast<int32_t>(free_list_.size()) >= num_needed;
}

int32_t PagedKVCacheManager::blocks_needed_for_next_token(int32_t seq_id) const {
    auto it = seq_tables_.find(seq_id);
    if (it == seq_tables_.end()) {
        return 1;
    }
    const SequenceKVTable& tbl = it->second;
    const int32_t offset = tbl.seq_len % block_size_;
    if (offset == 0) {
        return 1;
    }
    const int32_t tail_blk = tbl.block_ids.back();
    return (ref_counts_[tail_blk] > 1) ? 1 : 0;
}

int32_t PagedKVCacheManager::alloc_physical_block() {
    if (free_list_.empty()) {
        return -1;
    }
    const int32_t blk = free_list_.back();
    free_list_.pop_back();
    ref_counts_[blk] = 1;
    return blk;
}

void PagedKVCacheManager::release_physical_block(int32_t phys_block) {
    if (phys_block < 0 || phys_block >= num_blocks_) {
        return;
    }
    if (ref_counts_[phys_block] <= 0) {
        return;
    }
    ref_counts_[phys_block] -= 1;
    if (ref_counts_[phys_block] == 0) {
        free_list_.push_back(phys_block);
    }
}

bool PagedKVCacheManager::allocate_sequence(int32_t seq_id) {
    if (has_sequence(seq_id)) {
        return false;
    }
    SequenceKVTable tbl;
    const int32_t max_blocks = std::min<int32_t>(
        num_blocks_,
        (cfg_.max_seq_len + block_size_ - 1) / block_size_);
    tbl.block_ids.reserve(static_cast<std::size_t>(std::max<int32_t>(1, max_blocks)));
    seq_tables_.emplace(seq_id, std::move(tbl));
    return true;
}

bool PagedKVCacheManager::fork_sequence(int32_t src_seq_id, int32_t dst_seq_id) {
    auto it = seq_tables_.find(src_seq_id);
    if (it == seq_tables_.end() || has_sequence(dst_seq_id)) {
        return false;
    }
    SequenceKVTable copy = it->second;
    const int32_t max_blocks = std::min<int32_t>(
        num_blocks_,
        (cfg_.max_seq_len + block_size_ - 1) / block_size_);
    copy.block_ids.reserve(static_cast<std::size_t>(std::max<int32_t>(1, max_blocks)));
    for (int32_t blk : copy.block_ids) {
        ref_counts_[blk] += 1;
    }
    seq_tables_.emplace(dst_seq_id, std::move(copy));
    return true;
}

void PagedKVCacheManager::free_sequence(int32_t seq_id) {
    auto it = seq_tables_.find(seq_id);
    if (it == seq_tables_.end()) {
        return;
    }
    for (int32_t blk : it->second.block_ids) {
        release_physical_block(blk);
    }
    seq_tables_.erase(it);
}

bool PagedKVCacheManager::append_token_slot(int32_t seq_id, int32_t& out_phys_block, int32_t& out_offset) {
    auto it = seq_tables_.find(seq_id);
    if (it == seq_tables_.end()) {
        return false;
    }
    SequenceKVTable& tbl = it->second;
    const int32_t offset = tbl.seq_len % block_size_;

    if (offset == 0) {
        const int32_t new_blk = alloc_physical_block();
        if (new_blk < 0) {
            return false;
        }
        tbl.block_ids.push_back(new_blk);
        out_phys_block = new_blk;
        out_offset = 0;
    } else {
        int32_t tail_blk = tbl.block_ids.back();
        if (ref_counts_[tail_blk] > 1) {
            // Copy-on-Write: isolate shared partial block before writing new token
            const int32_t cow_blk = alloc_physical_block();
            if (cow_blk < 0) {
                return false;
            }
            const std::size_t stride = block_stride_floats();
            std::memcpy(
                pool_.get() + static_cast<std::size_t>(cow_blk) * stride,
                pool_.get() + static_cast<std::size_t>(tail_blk) * stride,
                stride * sizeof(float));
            release_physical_block(tail_blk);
            tbl.block_ids.back() = cow_blk;
            tail_blk = cow_blk;
            cow_copies_ += 1;
        }
        out_phys_block = tail_blk;
        out_offset = offset;
    }

    tbl.seq_len += 1;
    return true;
}

float* PagedKVCacheManager::k_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) {
    const std::size_t idx =
        static_cast<std::size_t>(phys_block) * block_stride_floats()
        + static_cast<std::size_t>(layer) * layer_stride_floats()
        + static_cast<std::size_t>(offset) * kv_dim_;
    return pool_.get() + idx;
}

const float* PagedKVCacheManager::k_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) const {
    const std::size_t idx =
        static_cast<std::size_t>(phys_block) * block_stride_floats()
        + static_cast<std::size_t>(layer) * layer_stride_floats()
        + static_cast<std::size_t>(offset) * kv_dim_;
    return pool_.get() + idx;
}

float* PagedKVCacheManager::v_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) {
    const std::size_t kv_plane = static_cast<std::size_t>(block_size_) * kv_dim_;
    const std::size_t idx =
        static_cast<std::size_t>(phys_block) * block_stride_floats()
        + static_cast<std::size_t>(layer) * layer_stride_floats()
        + kv_plane
        + static_cast<std::size_t>(offset) * kv_dim_;
    return pool_.get() + idx;
}

const float* PagedKVCacheManager::v_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) const {
    const std::size_t kv_plane = static_cast<std::size_t>(block_size_) * kv_dim_;
    const std::size_t idx =
        static_cast<std::size_t>(phys_block) * block_stride_floats()
        + static_cast<std::size_t>(layer) * layer_stride_floats()
        + kv_plane
        + static_cast<std::size_t>(offset) * kv_dim_;
    return pool_.get() + idx;
}

void PagedKVCacheManager::write_kv(int32_t layer, int32_t phys_block, int32_t offset, const float* k, const float* v) {
    std::memcpy(k_slot_ptr(layer, phys_block, offset), k, static_cast<std::size_t>(kv_dim_) * sizeof(float));
    std::memcpy(v_slot_ptr(layer, phys_block, offset), v, static_cast<std::size_t>(kv_dim_) * sizeof(float));
}

const SequenceKVTable& PagedKVCacheManager::get_table(int32_t seq_id) const {
    auto it = seq_tables_.find(seq_id);
    if (it == seq_tables_.end()) {
        throw std::runtime_error("PagedKVCacheManager: unknown seq_id");
    }
    return it->second;
}

int32_t PagedKVCacheManager::seq_len(int32_t seq_id) const {
    return get_table(seq_id).seq_len;
}

int32_t PagedKVCacheManager::block_ref_count(int32_t phys_block) const {
    if (phys_block < 0 || phys_block >= num_blocks_) {
        return 0;
    }
    return ref_counts_[phys_block];
}

KVTelemetry PagedKVCacheManager::telemetry() const {
    KVTelemetry t{};
    t.total_blocks = num_blocks_;
    t.free_blocks = static_cast<int32_t>(free_list_.size());
    t.used_blocks = num_blocks_ - t.free_blocks;
    t.active_sequences = static_cast<int32_t>(seq_tables_.size());
    t.cow_copies = cow_copies_;

    const std::size_t block_bytes = bytes_per_block();
    const std::size_t token_bytes = bytes_per_token();
    t.allocated_bytes = static_cast<std::size_t>(t.used_blocks) * block_bytes;

    // Deduplicate physical blocks so prefix-shared slots are counted once (conservation: physical_utilization <= 1.0).
    std::vector<int32_t> max_slots(static_cast<std::size_t>(num_blocks_), 0);
    std::size_t logical_tokens = 0;
    int32_t logical_blocks = 0;

    for (const auto& kv : seq_tables_) {
        const SequenceKVTable& tbl = kv.second;
        logical_tokens += static_cast<std::size_t>(tbl.seq_len);
        if (tbl.seq_len > 0) {
            logical_blocks += (tbl.seq_len + block_size_ - 1) / block_size_;
        }
        for (std::size_t lb = 0; lb < tbl.block_ids.size(); ++lb) {
            const int32_t phys = tbl.block_ids[lb];
            const int32_t rem = tbl.seq_len - static_cast<int32_t>(lb) * block_size_;
            const int32_t used = (rem > 0) ? std::min(block_size_, rem) : 0;
            if (phys >= 0 && phys < num_blocks_) {
                if (used > max_slots[phys]) {
                    max_slots[phys] = used;
                }
            }
        }
    }

    std::size_t physical_slots = 0;
    for (int32_t s : max_slots) {
        physical_slots += static_cast<std::size_t>(s);
    }

    t.physical_used_slots = physical_slots;
    t.physical_active_bytes = physical_slots * token_bytes;
    t.active_bytes = t.physical_active_bytes;
    t.physical_utilization = (t.allocated_bytes > 0)
        ? (static_cast<double>(t.physical_active_bytes) / static_cast<double>(t.allocated_bytes))
        : 0.0;
    t.memory_utilization = t.physical_utilization;

    t.logical_tokens = logical_tokens;
    t.logical_active_bytes = logical_tokens * token_bytes;
    t.logical_blocks_without_sharing = logical_blocks;
    t.prefix_sharing_saved_blocks = std::max(0, logical_blocks - t.used_blocks);
    t.prefix_sharing_saved_bytes = static_cast<std::size_t>(t.prefix_sharing_saved_blocks) * block_bytes;
    t.contiguous_worst_case_bytes =
        static_cast<std::size_t>(t.active_sequences) * cfg_.max_seq_len * token_bytes;
    return t;
}

void PagedKVCacheManager::compute_head_attention(
    const SequenceKVTable& tbl,
    int32_t layer,
    int32_t head,
    int32_t len,
    const float* qh,
    float* scores,
    float* oh,
    bool use_avx2) const {
    const int32_t kv_mul = cfg_.kv_mul();
    const int32_t kv_h = head / kv_mul;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    int32_t t = 0;
    for (std::size_t lb = 0; lb < tbl.block_ids.size() && t < len; ++lb) {
        const int32_t phys_blk = tbl.block_ids[lb];
        const int32_t tokens_in_blk = std::min(block_size_, len - t);
        const float* k_base = k_slot_ptr(layer, phys_blk, 0);

        for (int32_t off = 0; off < tokens_in_blk; ++off) {
            const float* kh = k_base + static_cast<std::size_t>(off) * kv_dim_ + kv_h * head_dim_;
            float dot = 0.0f;
            if (use_avx2) {
                dot = dot_fp32_avx2(qh, kh, head_dim_);
            } else {
                for (int32_t d = 0; d < head_dim_; ++d) {
                    dot += qh[d] * kh[d];
                }
            }
            scores[t + off] = dot * scale;
        }
        t += tokens_in_blk;
    }

    if (use_avx2) {
        softmax_avx2(scores, len);
    } else {
        softmax_naive(scores, len);
    }

    std::memset(oh, 0, static_cast<std::size_t>(head_dim_) * sizeof(float));

    t = 0;
    for (std::size_t lb = 0; lb < tbl.block_ids.size() && t < len; ++lb) {
        const int32_t phys_blk = tbl.block_ids[lb];
        const int32_t tokens_in_blk = std::min(block_size_, len - t);
        const float* v_base = v_slot_ptr(layer, phys_blk, 0);

        for (int32_t off = 0; off < tokens_in_blk; ++off) {
            const float weight = scores[t + off];
            const float* vh = v_base + static_cast<std::size_t>(off) * kv_dim_ + kv_h * head_dim_;
            if (use_avx2) {
                fmadd_vec_avx2(oh, vh, weight, head_dim_);
            } else {
                for (int32_t d = 0; d < head_dim_; ++d) {
                    oh[d] += vh[d] * weight;
                }
            }
        }
        t += tokens_in_blk;
    }
}

void PagedKVCacheManager::paged_attention_decode(
    int32_t seq_id,
    int32_t layer,
    const float* q,
    float* out,
    bool use_avx2,
    ArenaAllocator* scratch,
    int32_t attend_len) const {
    const SequenceKVTable& tbl = get_table(seq_id);
    const int32_t len = (attend_len > 0 && attend_len <= tbl.seq_len) ? attend_len : tbl.seq_len;
    if (len <= 0) {
        std::memset(out, 0, static_cast<std::size_t>(cfg_.n_heads) * head_dim_ * sizeof(float));
        return;
    }

    ArenaScope scope(scratch);
    std::vector<float> fallback_scores;
    float* scores = nullptr;
    if (scratch) {
        scores = scratch->alloc_aligned<float>(len);
    } else {
        fallback_scores.resize(len);
        scores = fallback_scores.data();
    }

    const int32_t n_heads = cfg_.n_heads;
    for (int32_t h = 0; h < n_heads; ++h) {
        compute_head_attention(
            tbl, layer, h, len,
            q + static_cast<std::size_t>(h) * head_dim_,
            scores,
            out + static_cast<std::size_t>(h) * head_dim_,
            use_avx2);
    }
}

void PagedKVCacheManager::paged_attention_batch_decode(
    const std::vector<int32_t>& seq_ids,
    int32_t layer,
    const float* Q,
    float* Out,
    bool use_avx2,
    ArenaAllocator* scratch) const {
    const int32_t B = static_cast<int32_t>(seq_ids.size());
    if (B <= 0) return;

    const int32_t n_heads = cfg_.n_heads;
    const int32_t q_dim = n_heads * head_dim_;

    // Stack fast-path up to 64 sequences to avoid heap allocations in steady-state batching.
    const SequenceKVTable* stack_tables[64];
    std::vector<const SequenceKVTable*> heap_tables;
    const SequenceKVTable** tables = stack_tables;
    if (B > 64) {
        heap_tables.resize(B);
        tables = heap_tables.data();
    }

    int32_t max_len = 0;
    for (int32_t b = 0; b < B; ++b) {
        tables[b] = &get_table(seq_ids[b]);
        if (tables[b]->seq_len > max_len) {
            max_len = tables[b]->seq_len;
        }
    }

    if (max_len <= 0) {
        std::memset(Out, 0, static_cast<std::size_t>(B) * q_dim * sizeof(float));
        return;
    }

    ArenaScope scope(scratch);
    const std::size_t total_scores = static_cast<std::size_t>(B) * n_heads * max_len;
    std::vector<float> fallback_scores;
    float* all_scores = nullptr;
    if (scratch) {
        all_scores = scratch->alloc_aligned<float>(total_scores);
    } else {
        fallback_scores.resize(total_scores);
        all_scores = fallback_scores.data();
    }

    const int32_t total_bh = B * n_heads;
#pragma omp parallel for schedule(guided) if (total_bh >= 4)
    for (int32_t bh = 0; bh < total_bh; ++bh) {
        const int32_t b = bh / n_heads;
        const int32_t h = bh % n_heads;
        const SequenceKVTable* tbl = tables[b];
        const int32_t len = tbl->seq_len;
        float* oh = Out + static_cast<std::size_t>(b) * q_dim + static_cast<std::size_t>(h) * head_dim_;
        if (len <= 0) {
            std::memset(oh, 0, static_cast<std::size_t>(head_dim_) * sizeof(float));
            continue;
        }
        const float* qh = Q + static_cast<std::size_t>(b) * q_dim + static_cast<std::size_t>(h) * head_dim_;
        float* scores = all_scores + static_cast<std::size_t>(bh) * max_len;
        compute_head_attention(*tbl, layer, h, len, qh, scores, oh, use_avx2);
    }
}

void dense_attention_reference(
    float* out,
    const float* q,
    const float* k_cache,
    const float* v_cache,
    int32_t seq_len,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim) {
    const int32_t kv_dim = n_kv_heads * head_dim;
    const int32_t kv_mul = n_heads / n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(seq_len);

    for (int32_t h = 0; h < n_heads; ++h) {
        const float* qh = q + h * head_dim;
        const int32_t kv_h = h / kv_mul;

        for (int32_t t = 0; t < seq_len; ++t) {
            const float* kh = k_cache + static_cast<std::size_t>(t) * kv_dim + kv_h * head_dim;
            float dot = 0.0f;
            for (int32_t d = 0; d < head_dim; ++d) {
                dot += qh[d] * kh[d];
            }
            scores[t] = dot * scale;
        }

        softmax_naive(scores.data(), seq_len);

        float* oh = out + h * head_dim;
        std::memset(oh, 0, static_cast<std::size_t>(head_dim) * sizeof(float));
        for (int32_t t = 0; t < seq_len; ++t) {
            const float w = scores[t];
            const float* vh = v_cache + static_cast<std::size_t>(t) * kv_dim + kv_h * head_dim;
            for (int32_t d = 0; d < head_dim; ++d) {
                oh[d] += vh[d] * w;
            }
        }
    }
}

} // namespace mini_infer
