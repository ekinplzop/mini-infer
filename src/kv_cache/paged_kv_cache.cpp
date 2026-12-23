#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/kernels.h"
#include "mini_infer/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <stdexcept>

namespace mini_infer {

namespace {

constexpr int kF16RoundMode = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

inline uint16_t fp32_to_fp16_scalar(float x) noexcept {
    const __m128 vf = _mm_set_ss(x);
    const __m128i vh = _mm_cvtps_ph(vf, kF16RoundMode);
    return static_cast<uint16_t>(_mm_extract_epi16(vh, 0));
}

inline float fp16_to_fp32_scalar(uint16_t h) noexcept {
    const __m128i vh = _mm_cvtsi32_si128(static_cast<int>(h));
    const __m128 vf = _mm_cvtph_ps(vh);
    return _mm_cvtss_f32(vf);
}

inline void convert_fp32_to_fp16_avx2(uint16_t* dst, const float* src, int32_t n) noexcept {
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vf = _mm256_loadu_ps(src + i);
        const __m128i vh = _mm256_cvtps_ph(vf, kF16RoundMode);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), vh);
    }
    for (; i < n; ++i) {
        dst[i] = fp32_to_fp16_scalar(src[i]);
    }
}

inline float hsum256_ps(__m256 acc) noexcept {
    __m128 low  = _mm256_castps256_ps128(acc);
    __m128 high = _mm256_extractf128_ps(acc, 1);
    low = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(low);
    __m128 sums = _mm_add_ps(low, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline float dot_fp32_avx2(const float* a, const float* b, int32_t n) noexcept {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline float dot_fp32_fp16_avx2(const float* a, const uint16_t* b, int32_t n) noexcept {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m256 vb = _mm256_cvtph_ps(vh);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < n; ++i) {
        sum += a[i] * fp16_to_fp32_scalar(b[i]);
    }
    return sum;
}

inline void load_fp16_to_fp32_avx2(float* acc, const uint16_t* v, int32_t n) noexcept {
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i));
        _mm256_storeu_ps(acc + i, _mm256_cvtph_ps(vh));
    }
    for (; i < n; ++i) {
        acc[i] = fp16_to_fp32_scalar(v[i]);
    }
}

inline void rescale_add_fp32_avx2(float* acc, float alpha, const float* v, int32_t n) noexcept {
    const __m256 va = _mm256_set1_ps(alpha);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vacc = _mm256_loadu_ps(acc + i);
        const __m256 vv   = _mm256_loadu_ps(v + i);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vacc, va, vv));
    }
    for (; i < n; ++i) {
        acc[i] = acc[i] * alpha + v[i];
    }
}

inline void fmadd_fp32_avx2(float* acc, const float* v, float w, int32_t n) noexcept {
    const __m256 vw = _mm256_set1_ps(w);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vacc = _mm256_loadu_ps(acc + i);
        const __m256 vv   = _mm256_loadu_ps(v + i);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vv, vw, vacc));
    }
    for (; i < n; ++i) {
        acc[i] += v[i] * w;
    }
}

inline void rescale_add_fp16_avx2(float* acc, float alpha, const uint16_t* v, int32_t n) noexcept {
    const __m256 va = _mm256_set1_ps(alpha);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vacc = _mm256_loadu_ps(acc + i);
        const __m128i vh  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i));
        const __m256 vv   = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vacc, va, vv));
    }
    for (; i < n; ++i) {
        acc[i] = acc[i] * alpha + fp16_to_fp32_scalar(v[i]);
    }
}

inline void fmadd_fp16_avx2(float* acc, const uint16_t* v, float w, int32_t n) noexcept {
    const __m256 vw = _mm256_set1_ps(w);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vacc = _mm256_loadu_ps(acc + i);
        const __m128i vh  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i));
        const __m256 vv   = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vv, vw, vacc));
    }
    for (; i < n; ++i) {
        acc[i] += fp16_to_fp32_scalar(v[i]) * w;
    }
}

inline void scale_store_avx2(float* dst, const float* acc, float inv_l, int32_t n) noexcept {
    const __m256 vs = _mm256_set1_ps(inv_l);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(acc + i), vs));
    }
    for (; i < n; ++i) {
        dst[i] = acc[i] * inv_l;
    }
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline std::size_t next_pow2(std::size_t v) noexcept {
    std::size_t p = 1;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

} // namespace

uint64_t PagedKVCacheManager::compute_block_hash(
    uint64_t parent_hash,
    const int32_t* tokens,
    int32_t count) noexcept {
    uint64_t h = splitmix64(parent_hash ^ 0xCBF29CE484222325ULL);
    for (int32_t i = 0; i < count; ++i) {
        const uint64_t t = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h = splitmix64(h ^ (t + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2)));
    }
    // Avoid zero hash collision with sentinel if ever used as a raw tag
    return (h == 0) ? 0xD6E8FEB86659FD93ULL : h;
}

PagedKVCacheManager::PagedKVCacheManager(const ModelConfig& cfg, int32_t num_blocks)
    : cfg_(cfg),
      kv_dtype_(cfg.kv_dtype),
      elem_bytes_(cfg.kv_dtype == KVDType::FP16 ? sizeof(uint16_t) : sizeof(float)),
      num_blocks_(num_blocks),
      block_size_(cfg.kv_block_size),
      n_layers_(cfg.n_layers),
      n_kv_heads_(cfg.n_kv_heads),
      head_dim_(cfg.head_dim()),
      kv_dim_(cfg.kv_dim()) {
    if (num_blocks <= 0 || block_size_ <= 0) {
        throw std::invalid_argument("PagedKVCacheManager: invalid num_blocks or block_size");
    }
    const std::size_t total_bytes = static_cast<std::size_t>(num_blocks_) * bytes_per_block();
    pool_ = make_aligned_array<uint8_t>(total_bytes);
    std::memset(pool_.get(), 0, total_bytes);

    ref_counts_.assign(static_cast<std::size_t>(num_blocks_), 0);
    block_hashes_.assign(static_cast<std::size_t>(num_blocks_), 0);
    block_has_hash_.assign(static_cast<std::size_t>(num_blocks_), 0);
    lru_prev_.assign(static_cast<std::size_t>(num_blocks_), -1);
    lru_next_.assign(static_cast<std::size_t>(num_blocks_), -1);
    in_lru_.assign(static_cast<std::size_t>(num_blocks_), 0);

    free_list_.reserve(static_cast<std::size_t>(num_blocks_));
    for (int32_t b = num_blocks_ - 1; b >= 0; --b) {
        free_list_.push_back(b);
    }

    const std::size_t table_cap = next_pow2(std::max<std::size_t>(16, static_cast<std::size_t>(num_blocks_) * 4));
    hash_table_.assign(table_cap, HashSlot{});
    hash_mask_ = table_cap - 1;
}

std::size_t PagedKVCacheManager::layer_stride_elems() const noexcept {
    return static_cast<std::size_t>(2) * block_size_ * kv_dim_;
}

std::size_t PagedKVCacheManager::block_stride_elems() const noexcept {
    return static_cast<std::size_t>(n_layers_) * layer_stride_elems();
}

void PagedKVCacheManager::lru_push_back(int32_t blk) noexcept {
    if (blk < 0 || blk >= num_blocks_ || in_lru_[blk]) {
        return;
    }
    lru_prev_[blk] = lru_tail_;
    lru_next_[blk] = -1;
    if (lru_tail_ >= 0) {
        lru_next_[lru_tail_] = blk;
    } else {
        lru_head_ = blk;
    }
    lru_tail_ = blk;
    in_lru_[blk] = 1;
    evictable_count_ += 1;
}

void PagedKVCacheManager::lru_remove(int32_t blk) noexcept {
    if (blk < 0 || blk >= num_blocks_ || !in_lru_[blk]) {
        return;
    }
    const int32_t prev = lru_prev_[blk];
    const int32_t next = lru_next_[blk];
    if (prev >= 0) {
        lru_next_[prev] = next;
    } else {
        lru_head_ = next;
    }
    if (next >= 0) {
        lru_prev_[next] = prev;
    } else {
        lru_tail_ = prev;
    }
    lru_prev_[blk] = -1;
    lru_next_[blk] = -1;
    in_lru_[blk] = 0;
    evictable_count_ -= 1;
}

int32_t PagedKVCacheManager::hash_find(uint64_t key) const noexcept {
    if (hash_table_.empty()) {
        return -1;
    }
    std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & hash_mask_;
    for (std::size_t probe = 0; probe < hash_table_.size(); ++probe) {
        const HashSlot& s = hash_table_[idx];
        if (!s.occupied) {
            return -1;
        }
        if (s.key == key) {
            return s.block;
        }
        idx = (idx + 1) & hash_mask_;
    }
    return -1;
}

bool PagedKVCacheManager::hash_insert(uint64_t key, int32_t blk) noexcept {
    if (hash_table_.empty()) {
        return false;
    }
    std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & hash_mask_;
    for (std::size_t probe = 0; probe < hash_table_.size(); ++probe) {
        HashSlot& s = hash_table_[idx];
        if (!s.occupied) {
            s.key = key;
            s.block = blk;
            s.occupied = true;
            return true;
        }
        if (s.key == key) {
            return false;
        }
        idx = (idx + 1) & hash_mask_;
    }
    return false;
}

void PagedKVCacheManager::hash_erase(uint64_t key, int32_t blk) noexcept {
    if (hash_table_.empty()) {
        return;
    }
    std::size_t idx = static_cast<std::size_t>(splitmix64(key)) & hash_mask_;
    bool found = false;
    for (std::size_t probe = 0; probe < hash_table_.size(); ++probe) {
        const HashSlot& s = hash_table_[idx];
        if (!s.occupied) {
            return;
        }
        if (s.key == key) {
            if (s.block != blk) {
                return;
            }
            found = true;
            break;
        }
        idx = (idx + 1) & hash_mask_;
    }
    if (!found) {
        return;
    }

    // Knuth Algorithm R backward-shift deletion (no tombstones, O(1) amortized, zero allocations)
    std::size_t hole = idx;
    std::size_t cur = (hole + 1) & hash_mask_;
    while (hash_table_[cur].occupied) {
        const std::size_t home = static_cast<std::size_t>(splitmix64(hash_table_[cur].key)) & hash_mask_;
        const bool in_range = (hole <= cur)
            ? (home > hole && home <= cur)
            : (home > hole || home <= cur);
        if (!in_range) {
            hash_table_[hole] = hash_table_[cur];
            hole = cur;
        }
        cur = (cur + 1) & hash_mask_;
    }
    hash_table_[hole] = HashSlot{};
}

void PagedKVCacheManager::set_prefix_caching(bool enabled) {
    if (prefix_caching_enabled_ == enabled) {
        return;
    }
    if (!enabled) {
        clear_prefix_cache();
        for (int32_t blk = 0; blk < num_blocks_; ++blk) {
            if (block_has_hash_[blk]) {
                hash_erase(block_hashes_[blk], blk);
                block_has_hash_[blk] = 0;
                block_hashes_[blk] = 0;
            }
        }
    }
    prefix_caching_enabled_ = enabled;
}

void PagedKVCacheManager::clear_prefix_cache() {
    while (lru_head_ >= 0) {
        const int32_t blk = lru_head_;
        lru_remove(blk);
        if (block_has_hash_[blk]) {
            hash_erase(block_hashes_[blk], blk);
            block_has_hash_[blk] = 0;
            block_hashes_[blk] = 0;
        }
        free_list_.push_back(blk);
    }
}

void PagedKVCacheManager::commit_tokens_for_apc(int32_t seq_id, const int32_t* tokens, int32_t count) {
    if (!prefix_caching_enabled_ || count <= 0 || !tokens) {
        return;
    }
    auto it = seq_tables_.find(seq_id);
    if (it == seq_tables_.end()) {
        return;
    }
    SequenceKVTable& tbl = it->second;
    const int32_t sealed_before_append = tbl.hashed_blocks * block_size_;
    const int32_t expected_pending = tbl.seq_len - count - sealed_before_append;
    // If sequence length diverged from pending tracking (e.g., partial direct write), skip sealing safely.
    if (expected_pending < 0 || static_cast<int32_t>(tbl.pending_block_tokens.size()) != expected_pending) {
        return;
    }

    for (int32_t i = 0; i < count; ++i) {
        tbl.pending_block_tokens.push_back(tokens[i]);
        if (static_cast<int32_t>(tbl.pending_block_tokens.size()) == block_size_) {
            if (tbl.hashed_blocks < static_cast<int32_t>(tbl.block_ids.size())) {
                const int32_t phys = tbl.block_ids[tbl.hashed_blocks];
                const uint64_t h = compute_block_hash(
                    tbl.last_block_hash,
                    tbl.pending_block_tokens.data(),
                    block_size_);
                if (phys >= 0 && phys < num_blocks_ && !block_has_hash_[phys] && hash_find(h) < 0) {
                    if (hash_insert(h, phys)) {
                        block_hashes_[phys] = h;
                        block_has_hash_[phys] = 1;
                    }
                }
                tbl.last_block_hash = h;
                tbl.hashed_blocks += 1;
            }
            tbl.pending_block_tokens.clear();
        }
    }
}

PrefixMatchEstimate PagedKVCacheManager::estimate_prefix_match(const std::vector<int32_t>& prompt_tokens) const {
    PrefixMatchEstimate est{};
    if (!prefix_caching_enabled_ || prompt_tokens.size() <= 1) {
        return est;
    }
    // Leave at least 1 trailing prompt token for forward prefill so first-step logits are produced.
    const int32_t max_full_blocks = (static_cast<int32_t>(prompt_tokens.size()) - 1) / block_size_;
    uint64_t parent_hash = 0;
    for (int32_t lb = 0; lb < max_full_blocks; ++lb) {
        const uint64_t h = compute_block_hash(
            parent_hash,
            prompt_tokens.data() + static_cast<std::size_t>(lb) * block_size_,
            block_size_);
        const int32_t blk = hash_find(h);
        if (blk < 0) {
            break;
        }
        est.matched_blocks += 1;
        if (in_lru_[blk]) {
            est.evictable_hit_blocks += 1;
        }
        parent_hash = h;
    }
    return est;
}

int32_t PagedKVCacheManager::match_or_fork_prefix(int32_t seq_id, const std::vector<int32_t>& prompt_tokens) {
    if (!has_sequence(seq_id)) {
        allocate_sequence(seq_id);
    }
    auto it = seq_tables_.find(seq_id);
    if (it == seq_tables_.end()) {
        return 0;
    }
    SequenceKVTable& tbl = it->second;
    if (tbl.seq_len > 0 || !prefix_caching_enabled_ || prompt_tokens.size() <= 1) {
        return 0;
    }

    // Always keep at least 1 trailing prompt token so forward_prefill produces next-token logits.
    const int32_t max_full_blocks = (static_cast<int32_t>(prompt_tokens.size()) - 1) / block_size_;
    uint64_t parent_hash = 0;
    for (int32_t lb = 0; lb < max_full_blocks; ++lb) {
        const uint64_t h = compute_block_hash(
            parent_hash,
            prompt_tokens.data() + static_cast<std::size_t>(lb) * block_size_,
            block_size_);
        const int32_t blk = hash_find(h);
        if (blk < 0) {
            apc_misses_ += static_cast<uint64_t>(max_full_blocks - lb);
            break;
        }
        apc_hits_ += 1;
        if (in_lru_[blk]) {
            lru_remove(blk);
            ref_counts_[blk] = 1;
            used_blocks_ += 1;
        } else {
            ref_counts_[blk] += 1;
        }
        tbl.block_ids.push_back(blk);
        tbl.seq_len += block_size_;
        tbl.hashed_blocks = lb + 1;
        tbl.last_block_hash = h;
        parent_hash = h;
    }
    tbl.pending_block_tokens.clear();
    return tbl.seq_len;
}

bool PagedKVCacheManager::has_sequence(int32_t seq_id) const {
    return seq_tables_.find(seq_id) != seq_tables_.end();
}

bool PagedKVCacheManager::can_allocate_blocks(int32_t num_needed) const noexcept {
    if (num_needed <= 0) {
        return true;
    }
    return (static_cast<int32_t>(free_list_.size()) + evictable_count_) >= num_needed;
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
    int32_t blk = -1;
    if (!free_list_.empty()) {
        blk = free_list_.back();
        free_list_.pop_back();
    } else if (evictable_count_ > 0 && lru_head_ >= 0) {
        blk = lru_head_;
        lru_remove(blk);
        if (block_has_hash_[blk]) {
            hash_erase(block_hashes_[blk], blk);
            block_has_hash_[blk] = 0;
            block_hashes_[blk] = 0;
        }
    } else {
        return -1;
    }
    ref_counts_[blk] = 1;
    used_blocks_ += 1;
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
        used_blocks_ -= 1;
        if (prefix_caching_enabled_ && block_has_hash_[phys_block] &&
            hash_find(block_hashes_[phys_block]) == phys_block) {
            lru_push_back(phys_block);
        } else {
            if (block_has_hash_[phys_block]) {
                hash_erase(block_hashes_[phys_block], phys_block);
                block_has_hash_[phys_block] = 0;
                block_hashes_[phys_block] = 0;
            }
            free_list_.push_back(phys_block);
        }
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
    tbl.pending_block_tokens.reserve(static_cast<std::size_t>(block_size_));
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
    copy.pending_block_tokens.reserve(static_cast<std::size_t>(block_size_));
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
            const std::size_t bbytes = bytes_per_block();
            std::memcpy(
                pool_.get() + static_cast<std::size_t>(cow_blk) * bbytes,
                pool_.get() + static_cast<std::size_t>(tail_blk) * bbytes,
                bbytes);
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

uint8_t* PagedKVCacheManager::k_slot_raw(int32_t layer, int32_t phys_block, int32_t offset) {
    const std::size_t elem_idx =
        static_cast<std::size_t>(phys_block) * block_stride_elems()
        + static_cast<std::size_t>(layer) * layer_stride_elems()
        + static_cast<std::size_t>(offset) * kv_dim_;
    return pool_.get() + elem_idx * elem_bytes_;
}

const uint8_t* PagedKVCacheManager::k_slot_raw(int32_t layer, int32_t phys_block, int32_t offset) const {
    const std::size_t elem_idx =
        static_cast<std::size_t>(phys_block) * block_stride_elems()
        + static_cast<std::size_t>(layer) * layer_stride_elems()
        + static_cast<std::size_t>(offset) * kv_dim_;
    return pool_.get() + elem_idx * elem_bytes_;
}

uint8_t* PagedKVCacheManager::v_slot_raw(int32_t layer, int32_t phys_block, int32_t offset) {
    const std::size_t kv_plane = static_cast<std::size_t>(block_size_) * kv_dim_;
    const std::size_t elem_idx =
        static_cast<std::size_t>(phys_block) * block_stride_elems()
        + static_cast<std::size_t>(layer) * layer_stride_elems()
        + kv_plane
        + static_cast<std::size_t>(offset) * kv_dim_;
    return pool_.get() + elem_idx * elem_bytes_;
}

const uint8_t* PagedKVCacheManager::v_slot_raw(int32_t layer, int32_t phys_block, int32_t offset) const {
    const std::size_t kv_plane = static_cast<std::size_t>(block_size_) * kv_dim_;
    const std::size_t elem_idx =
        static_cast<std::size_t>(phys_block) * block_stride_elems()
        + static_cast<std::size_t>(layer) * layer_stride_elems()
        + kv_plane
        + static_cast<std::size_t>(offset) * kv_dim_;
    return pool_.get() + elem_idx * elem_bytes_;
}

float* PagedKVCacheManager::k_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) {
    return reinterpret_cast<float*>(k_slot_raw(layer, phys_block, offset));
}

const float* PagedKVCacheManager::k_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) const {
    return reinterpret_cast<const float*>(k_slot_raw(layer, phys_block, offset));
}

float* PagedKVCacheManager::v_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) {
    return reinterpret_cast<float*>(v_slot_raw(layer, phys_block, offset));
}

const float* PagedKVCacheManager::v_slot_ptr(int32_t layer, int32_t phys_block, int32_t offset) const {
    return reinterpret_cast<const float*>(v_slot_raw(layer, phys_block, offset));
}

uint16_t* PagedKVCacheManager::k_slot_ptr_f16(int32_t layer, int32_t phys_block, int32_t offset) {
    return reinterpret_cast<uint16_t*>(k_slot_raw(layer, phys_block, offset));
}

const uint16_t* PagedKVCacheManager::k_slot_ptr_f16(int32_t layer, int32_t phys_block, int32_t offset) const {
    return reinterpret_cast<const uint16_t*>(k_slot_raw(layer, phys_block, offset));
}

uint16_t* PagedKVCacheManager::v_slot_ptr_f16(int32_t layer, int32_t phys_block, int32_t offset) {
    return reinterpret_cast<uint16_t*>(v_slot_raw(layer, phys_block, offset));
}

const uint16_t* PagedKVCacheManager::v_slot_ptr_f16(int32_t layer, int32_t phys_block, int32_t offset) const {
    return reinterpret_cast<const uint16_t*>(v_slot_raw(layer, phys_block, offset));
}

void PagedKVCacheManager::write_kv(int32_t layer, int32_t phys_block, int32_t offset, const float* k, const float* v) {
    if (kv_dtype_ == KVDType::FP16) {
        convert_fp32_to_fp16_avx2(k_slot_ptr_f16(layer, phys_block, offset), k, kv_dim_);
        convert_fp32_to_fp16_avx2(v_slot_ptr_f16(layer, phys_block, offset), v, kv_dim_);
    } else {
        std::memcpy(k_slot_ptr(layer, phys_block, offset), k, static_cast<std::size_t>(kv_dim_) * sizeof(float));
        std::memcpy(v_slot_ptr(layer, phys_block, offset), v, static_cast<std::size_t>(kv_dim_) * sizeof(float));
    }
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
    t.evictable_blocks = evictable_count_;
    t.used_blocks = used_blocks_;
    t.active_sequences = static_cast<int32_t>(seq_tables_.size());
    t.cow_copies = cow_copies_;
    t.apc_hits = apc_hits_;
    t.apc_misses = apc_misses_;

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
    float* oh,
    bool use_avx2) const {
    const int32_t kv_mul = cfg_.kv_mul();
    const int32_t kv_h = head / kv_mul;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const std::size_t head_off = static_cast<std::size_t>(kv_h) * head_dim_;

    alignas(32) float stack_acc[256];
    std::vector<float> heap_acc;
    float* acc = stack_acc;
    if (head_dim_ > 256) {
        heap_acc.resize(static_cast<std::size_t>(head_dim_), 0.0f);
        acc = heap_acc.data();
    } else {
        std::memset(acc, 0, static_cast<std::size_t>(head_dim_) * sizeof(float));
    }

    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;

    // Single-pass Online Softmax over physical KV blocks (zero scores materialization)
    int32_t t = 0;
    if (kv_dtype_ == KVDType::FP16) {
        for (std::size_t lb = 0; lb < tbl.block_ids.size() && t < len; ++lb) {
            const int32_t phys_blk = tbl.block_ids[lb];
            const int32_t tokens_in_blk = std::min(block_size_, len - t);
            const uint16_t* k_base = k_slot_ptr_f16(layer, phys_blk, 0);
            const uint16_t* v_base = v_slot_ptr_f16(layer, phys_blk, 0);

            for (int32_t off = 0; off < tokens_in_blk; ++off) {
                const uint16_t* kh = k_base + static_cast<std::size_t>(off) * kv_dim_ + head_off;
                const uint16_t* vh = v_base + static_cast<std::size_t>(off) * kv_dim_ + head_off;
                float dot = 0.0f;
                if (use_avx2) {
                    dot = dot_fp32_fp16_avx2(qh, kh, head_dim_);
                } else {
                    for (int32_t d = 0; d < head_dim_; ++d) {
                        dot += qh[d] * fp16_to_fp32_scalar(kh[d]);
                    }
                }
                const float s = dot * scale;
                if (l == 0.0f) {
                    m = s;
                    l = 1.0f;
                    if (use_avx2) {
                        load_fp16_to_fp32_avx2(acc, vh, head_dim_);
                    } else {
                        for (int32_t d = 0; d < head_dim_; ++d) {
                            acc[d] = fp16_to_fp32_scalar(vh[d]);
                        }
                    }
                } else if (s > m) {
                    const float alpha = std::exp(m - s);
                    m = s;
                    l = l * alpha + 1.0f;
                    if (use_avx2) {
                        rescale_add_fp16_avx2(acc, alpha, vh, head_dim_);
                    } else {
                        for (int32_t d = 0; d < head_dim_; ++d) {
                            acc[d] = acc[d] * alpha + fp16_to_fp32_scalar(vh[d]);
                        }
                    }
                } else {
                    const float w = std::exp(s - m);
                    l += w;
                    if (use_avx2) {
                        fmadd_fp16_avx2(acc, vh, w, head_dim_);
                    } else {
                        for (int32_t d = 0; d < head_dim_; ++d) {
                            acc[d] += fp16_to_fp32_scalar(vh[d]) * w;
                        }
                    }
                }
            }
            t += tokens_in_blk;
        }
    } else {
        for (std::size_t lb = 0; lb < tbl.block_ids.size() && t < len; ++lb) {
            const int32_t phys_blk = tbl.block_ids[lb];
            const int32_t tokens_in_blk = std::min(block_size_, len - t);
            const float* k_base = k_slot_ptr(layer, phys_blk, 0);
            const float* v_base = v_slot_ptr(layer, phys_blk, 0);

            for (int32_t off = 0; off < tokens_in_blk; ++off) {
                const float* kh = k_base + static_cast<std::size_t>(off) * kv_dim_ + head_off;
                const float* vh = v_base + static_cast<std::size_t>(off) * kv_dim_ + head_off;
                float dot = 0.0f;
                if (use_avx2) {
                    dot = dot_fp32_avx2(qh, kh, head_dim_);
                } else {
                    for (int32_t d = 0; d < head_dim_; ++d) {
                        dot += qh[d] * kh[d];
                    }
                }
                const float s = dot * scale;
                if (l == 0.0f) {
                    m = s;
                    l = 1.0f;
                    std::memcpy(acc, vh, static_cast<std::size_t>(head_dim_) * sizeof(float));
                } else if (s > m) {
                    const float alpha = std::exp(m - s);
                    m = s;
                    l = l * alpha + 1.0f;
                    if (use_avx2) {
                        rescale_add_fp32_avx2(acc, alpha, vh, head_dim_);
                    } else {
                        for (int32_t d = 0; d < head_dim_; ++d) {
                            acc[d] = acc[d] * alpha + vh[d];
                        }
                    }
                } else {
                    const float w = std::exp(s - m);
                    l += w;
                    if (use_avx2) {
                        fmadd_fp32_avx2(acc, vh, w, head_dim_);
                    } else {
                        for (int32_t d = 0; d < head_dim_; ++d) {
                            acc[d] += vh[d] * w;
                        }
                    }
                }
            }
            t += tokens_in_blk;
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (use_avx2) {
        scale_store_avx2(oh, acc, inv_l, head_dim_);
    } else {
        for (int32_t d = 0; d < head_dim_; ++d) {
            oh[d] = acc[d] * inv_l;
        }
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
    (void)scratch;
    const SequenceKVTable& tbl = get_table(seq_id);
    const int32_t len = (attend_len > 0 && attend_len <= tbl.seq_len) ? attend_len : tbl.seq_len;
    if (len <= 0) {
        std::memset(out, 0, static_cast<std::size_t>(cfg_.n_heads) * head_dim_ * sizeof(float));
        return;
    }

    const int32_t n_heads = cfg_.n_heads;
    for (int32_t h = 0; h < n_heads; ++h) {
        compute_head_attention(
            tbl, layer, h, len,
            q + static_cast<std::size_t>(h) * head_dim_,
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
    (void)scratch;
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

    const int32_t total_bh = B * n_heads;
    auto run_bh = [&](int32_t begin_bh, int32_t end_bh, int32_t) {
        for (int32_t bh = begin_bh; bh < end_bh; ++bh) {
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
            compute_head_attention(*tbl, layer, h, len, qh, oh, use_avx2);
        }
    };
    if (total_bh >= 4) {
        ThreadPool::global().parallel_for_1d(0, total_bh, 1, run_bh);
    } else {
        run_bh(0, total_bh, 0);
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
