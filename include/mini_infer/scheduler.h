#pragma once

#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"

#include <cstdint>
#include <deque>
#include <random>
#include <vector>

namespace mini_infer {

struct InferenceRequest {
    int32_t req_id = 0;
    std::vector<int32_t> prompt_tokens;
    int32_t max_new_tokens = 16;
    int32_t eos_token_id   = -1;

    // Optional per-request sampling config and multi-EOS list
    bool                 has_sampler_config = false;
    SamplerConfig        sampler_config{};
    std::vector<int32_t> stop_token_ids;

    std::vector<int32_t> generated_tokens;
    int32_t first_token_step = -1;
    int32_t finish_step      = -1;
    double  ttft_ms          = 0.0;
    double  latency_ms       = 0.0;
    int32_t preemptions      = 0;
    bool    finished         = false;
    bool    failed           = false;

    // Scheduler-managed internal state
    bool         rng_initialized = false;
    std::mt19937 rng{42};
    int32_t      prefill_pos = 0;
};

struct BatchRunMetrics {
    int32_t completed_requests        = 0;
    int32_t failed_requests           = 0;
    int32_t total_generated_tokens    = 0;
    int32_t total_steps               = 0;
    int32_t total_preemptions         = 0;
    int32_t peak_used_blocks          = 0;
    int32_t peak_saved_blocks         = 0;
    int32_t peak_evictable_blocks     = 0;
    double  peak_physical_utilization = 0.0;
    double  elapsed_ms                = 0.0;
    double  throughput_tok_s          = 0.0;
    double  avg_ttft_ms               = 0.0;
    double  avg_latency_ms            = 0.0;
};

/**
 * Iteration-level Continuous Batching Scheduler with:
 *   - KV-budget admission and oversized-request fast rejection
 *   - Recompute-based Preemption on KV memory exhaustion
 *   - Optional token-budgeted Chunked Prefill (reduces ITL spikes)
 *   - Automatic Block-Hash Prefix Caching (APC) & manual shared prefix fork
 *   - Per-request SamplerConfig with isolated deterministic RNG state
 *   - Pre-reserved member scratch buffers for zero-heap-allocation steady-state decode
 */
class ContinuousBatchScheduler {
public:
    explicit ContinuousBatchScheduler(
        int32_t max_num_seqs = 8,
        int32_t max_prefill_tokens_per_step = 0);

    void set_max_prefill_tokens_per_step(int32_t budget) noexcept {
        max_prefill_tokens_per_step_ = (budget > 0) ? budget : 0;
    }
    int32_t max_prefill_tokens_per_step() const noexcept { return max_prefill_tokens_per_step_; }

    void submit(InferenceRequest req);
    bool has_pending() const noexcept;

    /**
     * Prefills a shared system prompt prefix once into `kv_cache` under `prefix_seq_id` (< 0).
     * Subsequent admitted requests starting with `prefix_tokens` zero-copy fork shared blocks
     * and only prefill their unique suffix (triggering CoW on partial tail blocks when needed).
     */
    bool register_shared_prefix(
        const std::vector<int32_t>& prefix_tokens,
        LlamaModel& model,
        PagedKVCacheManager& kv_cache,
        int32_t prefix_seq_id = -1);
    void clear_shared_prefix(PagedKVCacheManager& kv_cache);
    bool has_shared_prefix() const noexcept { return has_shared_prefix_; }

    /**
     * Executes one iteration step (batched decode running requests + budgeted chunked prefill/admit).
     */
    void step(LlamaModel& model, PagedKVCacheManager& kv_cache, Sampler& sampler);

    BatchRunMetrics run_all(
        std::vector<InferenceRequest> requests,
        LlamaModel& model,
        PagedKVCacheManager& kv_cache,
        Sampler& sampler);

    const std::vector<InferenceRequest>& finished_requests() const noexcept { return finished_; }
    int32_t running_count() const noexcept { return static_cast<int32_t>(running_.size()); }
    int32_t prefilling_count() const noexcept { return static_cast<int32_t>(prefilling_.size()); }
    int32_t waiting_count() const noexcept { return static_cast<int32_t>(waiting_.size()); }
    int32_t total_preemptions() const noexcept { return total_preemptions_; }

private:
    bool is_stop_token(const InferenceRequest& req, int32_t tok) const noexcept;
    int32_t sample_for_request(
        InferenceRequest& req,
        const float* logits,
        int32_t vocab_size,
        Sampler& default_sampler);
    int32_t extra_blocks_for_chunk(
        const PagedKVCacheManager& kv_cache,
        int32_t seq_id,
        int32_t start_pos,
        int32_t chunk_len) const;
    bool advance_prefilling_front(
        LlamaModel& model,
        PagedKVCacheManager& kv_cache,
        Sampler& sampler,
        int32_t vocab_size,
        int32_t& prefill_budget);

    int32_t max_num_seqs_                = 8;
    int32_t max_prefill_tokens_per_step_ = 0;
    int32_t current_step_                = 0;
    int32_t total_preemptions_           = 0;

    std::deque<InferenceRequest> waiting_;
    std::vector<InferenceRequest> prefilling_;
    std::vector<InferenceRequest> running_;
    std::vector<InferenceRequest> finished_;
    std::vector<float> logits_buf_;

    // Pre-reserved steady-state scratch buffers (zero heap allocation in decode loop)
    std::vector<int32_t> batch_seq_ids_;
    std::vector<int32_t> batch_tokens_;
    std::vector<int32_t> batch_positions_;
    std::vector<int32_t> scratch_prefix_;

    bool has_shared_prefix_ = false;
    int32_t prefix_seq_id_  = -1;
    std::vector<int32_t> shared_prefix_tokens_;
};

/**
 * Traditional request-level Static Batching baseline:
 * waits for the longest sequence in each batch to complete before releasing slots
 * or admitting the next batch.
 */
BatchRunMetrics run_static_batch_baseline(
    std::vector<InferenceRequest> requests,
    int32_t batch_size,
    LlamaModel& model,
    PagedKVCacheManager& kv_cache,
    Sampler& sampler);

} // namespace mini_infer
