#pragma once

#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"

#include <cstdint>
#include <deque>
#include <vector>

namespace mini_infer {

struct InferenceRequest {
    int32_t req_id = 0;
    std::vector<int32_t> prompt_tokens;
    int32_t max_new_tokens = 16;
    int32_t eos_token_id   = -1;

    std::vector<int32_t> generated_tokens;
    int32_t first_token_step = -1;
    int32_t finish_step      = -1;
    double  ttft_ms          = 0.0;
    double  latency_ms       = 0.0;
    int32_t preemptions      = 0;
    bool    finished         = false;
};

struct BatchRunMetrics {
    int32_t completed_requests        = 0;
    int32_t total_generated_tokens    = 0;
    int32_t total_steps               = 0;
    int32_t total_preemptions         = 0;
    int32_t peak_used_blocks          = 0;
    int32_t peak_saved_blocks         = 0;
    double  peak_physical_utilization = 0.0;
    double  elapsed_ms                = 0.0;
    double  throughput_tok_s          = 0.0;
    double  avg_ttft_ms               = 0.0;
    double  avg_latency_ms            = 0.0;
};

/**
 * Iteration-level Continuous Batching Scheduler with KV-budget admission
 * and Recompute-based Preemption on KV memory exhaustion.
 */
class ContinuousBatchScheduler {
public:
    explicit ContinuousBatchScheduler(int32_t max_num_seqs = 8);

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
     * Executes one iteration step (admit waiting requests + prefill + batched decode running requests).
     */
    void step(LlamaModel& model, PagedKVCacheManager& kv_cache, Sampler& sampler);

    BatchRunMetrics run_all(
        std::vector<InferenceRequest> requests,
        LlamaModel& model,
        PagedKVCacheManager& kv_cache,
        Sampler& sampler);

    const std::vector<InferenceRequest>& finished_requests() const noexcept { return finished_; }
    int32_t running_count() const noexcept { return static_cast<int32_t>(running_.size()); }
    int32_t waiting_count() const noexcept { return static_cast<int32_t>(waiting_.size()); }
    int32_t total_preemptions() const noexcept { return total_preemptions_; }

private:
    int32_t max_num_seqs_      = 8;
    int32_t current_step_      = 0;
    int32_t total_preemptions_ = 0;

    std::deque<InferenceRequest> waiting_;
    std::vector<InferenceRequest> running_;
    std::vector<InferenceRequest> finished_;
    std::vector<float> logits_buf_;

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
