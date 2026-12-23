#include "mini_infer/scheduler.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace mini_infer {

ContinuousBatchScheduler::ContinuousBatchScheduler(
    int32_t max_num_seqs,
    int32_t max_prefill_tokens_per_step)
    : max_num_seqs_(std::max<int32_t>(1, max_num_seqs)),
      max_prefill_tokens_per_step_(max_prefill_tokens_per_step > 0 ? max_prefill_tokens_per_step : 0) {
    const std::size_t cap = static_cast<std::size_t>(max_num_seqs_);
    prefilling_.reserve(cap);
    running_.reserve(cap);
    finished_.reserve(cap * 4);
    batch_seq_ids_.reserve(cap);
    batch_tokens_.reserve(cap);
    batch_positions_.reserve(cap);
}

void ContinuousBatchScheduler::submit(InferenceRequest req) {
    if (req.max_new_tokens > 0) {
        req.generated_tokens.reserve(static_cast<std::size_t>(req.max_new_tokens));
    }
    if (req.has_sampler_config && !req.rng_initialized) {
        req.rng.seed(req.sampler_config.seed);
        req.rng_initialized = true;
    }
    req.prefill_pos = 0;
    req.finished = false;
    req.failed = false;
    waiting_.push_back(std::move(req));
}

bool ContinuousBatchScheduler::has_pending() const noexcept {
    return !waiting_.empty() || !prefilling_.empty() || !running_.empty();
}

bool ContinuousBatchScheduler::is_stop_token(const InferenceRequest& req, int32_t tok) const noexcept {
    if (req.eos_token_id >= 0 && tok == req.eos_token_id) {
        return true;
    }
    for (int32_t s : req.stop_token_ids) {
        if (tok == s) {
            return true;
        }
    }
    return false;
}

int32_t ContinuousBatchScheduler::sample_for_request(
    InferenceRequest& req,
    const float* logits,
    int32_t vocab_size,
    Sampler& default_sampler) {
    if (req.has_sampler_config) {
        if (!req.rng_initialized) {
            req.rng.seed(req.sampler_config.seed);
            req.rng_initialized = true;
        }
        return default_sampler.sample_with_config(logits, vocab_size, req.sampler_config, req.rng);
    }
    return default_sampler.sample(logits, vocab_size);
}

int32_t ContinuousBatchScheduler::extra_blocks_for_chunk(
    const PagedKVCacheManager& kv_cache,
    int32_t seq_id,
    int32_t start_pos,
    int32_t chunk_len) const {
    if (chunk_len <= 0) {
        return 0;
    }
    const int32_t blk_sz = kv_cache.block_size();
    const int32_t blocks_before = (start_pos + blk_sz - 1) / blk_sz;
    const int32_t blocks_after = (start_pos + chunk_len + blk_sz - 1) / blk_sz;
    int32_t needed = std::max<int32_t>(0, blocks_after - blocks_before);
    // Account for potential CoW isolation if appending into a shared partial tail block
    if (start_pos % blk_sz != 0 && kv_cache.has_sequence(seq_id)) {
        const auto& tbl = kv_cache.get_table(seq_id);
        if (!tbl.block_ids.empty() && kv_cache.block_ref_count(tbl.block_ids.back()) > 1) {
            needed += 1;
        }
    }
    return needed;
}

bool ContinuousBatchScheduler::advance_prefilling_front(
    LlamaModel& model,
    PagedKVCacheManager& kv_cache,
    Sampler& sampler,
    int32_t vocab_size,
    int32_t& prefill_budget) {
    if (prefilling_.empty() || prefill_budget <= 0) {
        return false;
    }

    InferenceRequest& req = prefilling_.front();
    const int32_t total_len = static_cast<int32_t>(req.prompt_tokens.size() + req.generated_tokens.size());
    const int32_t rem = total_len - req.prefill_pos;
    if (rem <= 0) {
        kv_cache.free_sequence(req.req_id);
        req.finished = true;
        req.failed = true;
        req.finish_step = current_step_;
        finished_.push_back(std::move(req));
        prefilling_.erase(prefilling_.begin());
        return true;
    }

    const int32_t chunk_len = std::min<int32_t>(rem, prefill_budget);
    const int32_t blocks_needed = extra_blocks_for_chunk(kv_cache, req.req_id, req.prefill_pos, chunk_len);
    if (!kv_cache.can_allocate_blocks(blocks_needed)) {
        return false;
    }

    scratch_prefix_.clear();
    scratch_prefix_.insert(scratch_prefix_.end(), req.prompt_tokens.begin(), req.prompt_tokens.end());
    scratch_prefix_.insert(scratch_prefix_.end(), req.generated_tokens.begin(), req.generated_tokens.end());

    const bool is_last_chunk = (req.prefill_pos + chunk_len == total_len);
    const bool ok = model.forward_prefill_slice(
        req.req_id,
        scratch_prefix_.data() + req.prefill_pos,
        chunk_len,
        req.prefill_pos,
        kv_cache,
        logits_buf_.data(),
        is_last_chunk);

    if (!ok) {
        kv_cache.free_sequence(req.req_id);
        req.finished = true;
        req.failed = true;
        req.finish_step = current_step_;
        finished_.push_back(std::move(req));
        prefilling_.erase(prefilling_.begin());
        return true;
    }

    req.prefill_pos += chunk_len;
    prefill_budget -= chunk_len;

    if (is_last_chunk) {
        const int32_t next_tok = sample_for_request(req, logits_buf_.data(), vocab_size, sampler);
        req.generated_tokens.push_back(next_tok);
        if (req.first_token_step < 0) {
            req.first_token_step = current_step_;
        }

        const bool hit_eos = is_stop_token(req, next_tok);
        const bool hit_max = (static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens);
        if (hit_eos || hit_max) {
            kv_cache.free_sequence(req.req_id);
            req.finished = true;
            req.finish_step = current_step_;
            finished_.push_back(std::move(req));
        } else {
            running_.push_back(std::move(req));
        }
        prefilling_.erase(prefilling_.begin());
    }
    return true;
}

bool ContinuousBatchScheduler::register_shared_prefix(
    const std::vector<int32_t>& prefix_tokens,
    LlamaModel& model,
    PagedKVCacheManager& kv_cache,
    int32_t prefix_seq_id) {
    clear_shared_prefix(kv_cache);
    if (prefix_tokens.empty()) {
        return false;
    }
    const int32_t blk_sz = kv_cache.block_size();
    const int32_t blocks_needed = (static_cast<int32_t>(prefix_tokens.size()) + blk_sz - 1) / blk_sz;
    if (!kv_cache.can_allocate_blocks(blocks_needed)) {
        return false;
    }
    if (!kv_cache.allocate_sequence(prefix_seq_id)) {
        return false;
    }
    const int32_t vocab_size = model.config().vocab_size;
    if (static_cast<int32_t>(logits_buf_.size()) < vocab_size) {
        logits_buf_.resize(vocab_size);
    }
    if (!model.forward_prefill(prefix_seq_id, prefix_tokens, 0, kv_cache, logits_buf_.data())) {
        kv_cache.free_sequence(prefix_seq_id);
        return false;
    }
    has_shared_prefix_ = true;
    prefix_seq_id_ = prefix_seq_id;
    shared_prefix_tokens_ = prefix_tokens;
    return true;
}

void ContinuousBatchScheduler::clear_shared_prefix(PagedKVCacheManager& kv_cache) {
    if (has_shared_prefix_) {
        kv_cache.free_sequence(prefix_seq_id_);
        has_shared_prefix_ = false;
        shared_prefix_tokens_.clear();
    }
}

void ContinuousBatchScheduler::step(LlamaModel& model, PagedKVCacheManager& kv_cache, Sampler& sampler) {
    const int32_t vocab_size = model.config().vocab_size;
    const std::size_t min_logits =
        static_cast<std::size_t>(std::max<int32_t>(1, max_num_seqs_)) * vocab_size;
    if (logits_buf_.size() < min_logits) {
        logits_buf_.resize(min_logits);
    }

    const int32_t blk_sz = kv_cache.block_size();

    // 1. Batched Decode phase for requests already active at the start of this step.
    //    Ensure KV block budget suffices for all surviving running sequences before batched forward.
    auto total_decode_blocks_needed = [&]() -> int32_t {
        int32_t sum = 0;
        for (const auto& r : running_) {
            sum += kv_cache.blocks_needed_for_next_token(r.req_id);
        }
        return sum;
    };

    while (!running_.empty() && !kv_cache.can_allocate_blocks(total_decode_blocks_needed())) {
        // Free in-flight prefilling request first before preempting active decoding sequences
        if (!prefilling_.empty()) {
            InferenceRequest victim = std::move(prefilling_.back());
            prefilling_.pop_back();
            kv_cache.free_sequence(victim.req_id);
            victim.prefill_pos = 0;
            victim.preemptions += 1;
            total_preemptions_ += 1;
            waiting_.push_front(std::move(victim));
            continue;
        }
        // Preempt most recently admitted (tail) sequence using recompute strategy
        InferenceRequest victim = std::move(running_.back());
        running_.pop_back();
        kv_cache.free_sequence(victim.req_id);
        victim.prefill_pos = 0;
        victim.preemptions += 1;
        total_preemptions_ += 1;
        waiting_.push_front(std::move(victim));
    }

    if (!running_.empty()) {
        const int32_t B = static_cast<int32_t>(running_.size());
        if (logits_buf_.size() < static_cast<std::size_t>(B) * vocab_size) {
            logits_buf_.resize(static_cast<std::size_t>(B) * vocab_size);
        }

        batch_seq_ids_.clear();
        batch_tokens_.clear();
        batch_positions_.clear();
        for (int32_t b = 0; b < B; ++b) {
            const InferenceRequest& req = running_[b];
            batch_seq_ids_.push_back(req.req_id);
            batch_tokens_.push_back(req.generated_tokens.back());
            batch_positions_.push_back(
                static_cast<int32_t>(req.prompt_tokens.size() + req.generated_tokens.size()) - 1);
        }

        const bool ok = model.forward_batch_decode(
            batch_seq_ids_, batch_tokens_, batch_positions_, kv_cache, logits_buf_.data());

        // In-place compaction keeps running_ zero-allocation in steady state
        std::size_t keep = 0;
        for (int32_t b = 0; b < B; ++b) {
            InferenceRequest& req = running_[b];
            if (!ok) {
                kv_cache.free_sequence(req.req_id);
                req.finished = true;
                req.failed = true;
                req.finish_step = current_step_;
                finished_.push_back(std::move(req));
                continue;
            }

            const float* req_logits = logits_buf_.data() + static_cast<std::size_t>(b) * vocab_size;
            const int32_t next_tok = sample_for_request(req, req_logits, vocab_size, sampler);
            req.generated_tokens.push_back(next_tok);

            const bool hit_eos = is_stop_token(req, next_tok);
            const bool hit_max = (static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens);
            if (hit_eos || hit_max) {
                kv_cache.free_sequence(req.req_id);
                req.finished = true;
                req.finish_step = current_step_;
                finished_.push_back(std::move(req));
            } else {
                if (keep != static_cast<std::size_t>(b)) {
                    running_[keep] = std::move(req);
                }
                keep += 1;
            }
        }
        running_.resize(keep);
    }

    // 2. Token-budgeted Chunked Prefill & Admission phase
    int32_t prefill_budget = (max_prefill_tokens_per_step_ > 0)
        ? max_prefill_tokens_per_step_
        : std::numeric_limits<int32_t>::max();

    // If running_ is empty and multiple prefilling_ requests somehow hold blocks without progress,
    // break Hold-and-Wait by rolling back the tail prefilling request to waiting_.
    if (running_.empty() && prefilling_.size() > 1 && !kv_cache.can_allocate_blocks(1)) {
        InferenceRequest victim = std::move(prefilling_.back());
        prefilling_.pop_back();
        kv_cache.free_sequence(victim.req_id);
        victim.prefill_pos = 0;
        victim.preemptions += 1;
        total_preemptions_ += 1;
        waiting_.push_front(std::move(victim));
    }

    // Continue any in-flight chunked prefill request first (FCFS)
    while (!prefilling_.empty() && prefill_budget > 0) {
        if (!advance_prefilling_front(model, kv_cache, sampler, vocab_size, prefill_budget)) {
            if (running_.empty() && prefilling_.size() > 1) {
                InferenceRequest victim = std::move(prefilling_.back());
                prefilling_.pop_back();
                kv_cache.free_sequence(victim.req_id);
                victim.prefill_pos = 0;
                victim.preemptions += 1;
                total_preemptions_ += 1;
                waiting_.push_front(std::move(victim));
                continue;
            }
            break;
        }
    }

    // Admit new waiting requests only when prefilling_ is empty to eliminate Hold-and-Wait deadlocks
    // across multiple partially prefilled sequences under tight KV budgets.
    while (prefilling_.empty() &&
           static_cast<int32_t>(running_.size() + prefilling_.size()) < max_num_seqs_ &&
           prefill_budget > 0 && !waiting_.empty()) {
        InferenceRequest& front = waiting_.front();
        const int32_t total_len =
            static_cast<int32_t>(front.prompt_tokens.size() + front.generated_tokens.size());
        const int32_t total_blocks_needed = (total_len + blk_sz - 1) / blk_sz;

        const bool prefix_active = has_shared_prefix_ && kv_cache.has_sequence(prefix_seq_id_);
        const int32_t pinned_blocks = prefix_active
            ? static_cast<int32_t>(kv_cache.get_table(prefix_seq_id_).block_ids.size())
            : 0;
        const int32_t usable_pool_blocks = std::max<int32_t>(0, kv_cache.total_blocks() - pinned_blocks);

        const int32_t shared_len = static_cast<int32_t>(shared_prefix_tokens_.size());
        bool can_fork_prefix = false;
        if (prefix_active &&
            shared_len > 0 && total_len > shared_len &&
            static_cast<int32_t>(front.prompt_tokens.size()) >= shared_len &&
            std::equal(shared_prefix_tokens_.begin(), shared_prefix_tokens_.end(), front.prompt_tokens.begin())) {
            can_fork_prefix = true;
        }

        const int32_t req_max_new_blocks = can_fork_prefix
            ? (std::max<int32_t>(0, total_blocks_needed - (shared_len / blk_sz)) +
               ((shared_len % blk_sz != 0) ? 1 : 0))
            : total_blocks_needed;

        // Fast-reject invalid or oversized requests accounting for pinned shared-prefix blocks
        if (total_len <= 0 || total_len >= model.config().max_seq_len ||
            req_max_new_blocks > usable_pool_blocks) {
            InferenceRequest bad = std::move(front);
            waiting_.pop_front();
            bad.finished = true;
            bad.failed = true;
            bad.finish_step = current_step_;
            finished_.push_back(std::move(bad));
            continue;
        }

        int32_t admission_blocks_needed = 0;
        bool use_apc = false;
        if (can_fork_prefix) {
            const int32_t shared_full = shared_len / blk_sz;
            if (max_prefill_tokens_per_step_ > 0) {
                const int32_t first_chunk = std::min<int32_t>(total_len - shared_len, prefill_budget);
                const int32_t after_first = (shared_len + first_chunk + blk_sz - 1) / blk_sz;
                admission_blocks_needed = std::max<int32_t>(0, after_first - shared_full) +
                                          ((shared_len % blk_sz != 0) ? 1 : 0);
            } else {
                admission_blocks_needed = std::max<int32_t>(0, total_blocks_needed - shared_full);
            }
        } else if (kv_cache.prefix_caching_enabled()) {
            use_apc = true;
            scratch_prefix_.clear();
            scratch_prefix_.insert(scratch_prefix_.end(), front.prompt_tokens.begin(), front.prompt_tokens.end());
            scratch_prefix_.insert(scratch_prefix_.end(), front.generated_tokens.begin(), front.generated_tokens.end());
            const PrefixMatchEstimate est = kv_cache.estimate_prefix_match(scratch_prefix_);
            const int32_t matched_len = est.matched_blocks * blk_sz;
            if (max_prefill_tokens_per_step_ > 0) {
                const int32_t first_chunk = std::min<int32_t>(total_len - matched_len, prefill_budget);
                const int32_t after_first = (matched_len + first_chunk + blk_sz - 1) / blk_sz;
                admission_blocks_needed = std::max<int32_t>(0, after_first - est.matched_blocks) +
                                          est.evictable_hit_blocks;
            } else {
                admission_blocks_needed = std::max<int32_t>(0, total_blocks_needed - est.matched_blocks) +
                                          est.evictable_hit_blocks;
            }
        } else {
            if (max_prefill_tokens_per_step_ > 0) {
                const int32_t first_chunk = std::min<int32_t>(total_len, prefill_budget);
                admission_blocks_needed = std::max<int32_t>(1, (first_chunk + blk_sz - 1) / blk_sz);
            } else {
                admission_blocks_needed = std::max<int32_t>(1, total_blocks_needed);
            }
        }

        if (!kv_cache.can_allocate_blocks(admission_blocks_needed)) {
            break;
        }

        InferenceRequest req = std::move(front);
        waiting_.pop_front();
        req.prefill_pos = 0;

        bool attached = false;
        if (can_fork_prefix && kv_cache.fork_sequence(prefix_seq_id_, req.req_id)) {
            req.prefill_pos = shared_len;
            attached = true;
        } else if (use_apc) {
            kv_cache.allocate_sequence(req.req_id);
            scratch_prefix_.clear();
            scratch_prefix_.insert(scratch_prefix_.end(), req.prompt_tokens.begin(), req.prompt_tokens.end());
            scratch_prefix_.insert(scratch_prefix_.end(), req.generated_tokens.begin(), req.generated_tokens.end());
            req.prefill_pos = kv_cache.match_or_fork_prefix(req.req_id, scratch_prefix_);
            attached = true;
        } else {
            attached = kv_cache.allocate_sequence(req.req_id);
        }

        if (!attached) {
            kv_cache.free_sequence(req.req_id);
            req.finished = true;
            req.failed = true;
            req.finish_step = current_step_;
            finished_.push_back(std::move(req));
            continue;
        }

        prefilling_.push_back(std::move(req));
        advance_prefilling_front(model, kv_cache, sampler, vocab_size, prefill_budget);
        if (!prefilling_.empty()) {
            // Stop admitting further requests until this chunked prefill finishes
            break;
        }
    }

    current_step_ += 1;
}

BatchRunMetrics ContinuousBatchScheduler::run_all(
    std::vector<InferenceRequest> requests,
    LlamaModel& model,
    PagedKVCacheManager& kv_cache,
    Sampler& sampler) {
    const int32_t vocab_size = model.config().vocab_size;
    sampler.reserve(vocab_size);
    int32_t max_sampling_entries = 0;
    for (const auto& r : requests) {
        if (r.has_sampler_config && r.sampler_config.temperature > 0.0f) {
            const int32_t needed = (r.sampler_config.top_k > 0 && r.sampler_config.top_k < vocab_size)
                ? r.sampler_config.top_k
                : vocab_size;
            max_sampling_entries = std::max(max_sampling_entries, needed);
        }
    }
    if (max_sampling_entries > 0) {
        sampler.reserve_workspace(max_sampling_entries);
    }

    waiting_.clear();
    prefilling_.clear();
    running_.clear();
    finished_.clear();
    finished_.reserve(requests.size());
    current_step_ = 0;
    total_preemptions_ = 0;

    for (auto& r : requests) {
        submit(std::move(r));
    }

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<double> step_end_ms;
    int32_t peak_used = 0;
    int32_t peak_saved = 0;
    int32_t peak_evictable = 0;
    double  peak_util = 0.0;

    while (has_pending()) {
        step(model, kv_cache, sampler);
        const KVTelemetry kv_tel = kv_cache.telemetry();
        peak_used      = std::max(peak_used, kv_tel.used_blocks);
        peak_saved     = std::max(peak_saved, kv_tel.prefix_sharing_saved_blocks);
        peak_evictable = std::max(peak_evictable, kv_tel.evictable_blocks);
        peak_util      = std::max(peak_util, kv_tel.physical_utilization);

        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        step_end_ms.push_back(ms);

        // Safety guard against impossible loops
        if (current_step_ > 100000) {
            throw std::runtime_error("ContinuousBatchScheduler exceeded max step guard");
        }
    }

    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();

    BatchRunMetrics m{};
    m.total_steps = current_step_;
    m.total_preemptions = total_preemptions_;
    m.peak_used_blocks = peak_used;
    m.peak_saved_blocks = peak_saved;
    m.peak_evictable_blocks = peak_evictable;
    m.peak_physical_utilization = peak_util;
    m.elapsed_ms = total_ms;

    double sum_ttft = 0.0;
    double sum_lat  = 0.0;
    for (auto& r : finished_) {
        if (r.failed) {
            m.failed_requests += 1;
            continue;
        }
        m.completed_requests += 1;
        m.total_generated_tokens += static_cast<int32_t>(r.generated_tokens.size());
        if (r.first_token_step >= 0 && r.first_token_step < static_cast<int32_t>(step_end_ms.size())) {
            r.ttft_ms = step_end_ms[r.first_token_step];
            sum_ttft += r.ttft_ms;
        }
        if (r.finish_step >= 0 && r.finish_step < static_cast<int32_t>(step_end_ms.size())) {
            r.latency_ms = step_end_ms[r.finish_step];
            sum_lat += r.latency_ms;
        }
    }

    m.throughput_tok_s = (total_ms > 0.0)
        ? (static_cast<double>(m.total_generated_tokens) * 1000.0 / total_ms)
        : 0.0;
    m.avg_ttft_ms = (m.completed_requests > 0) ? (sum_ttft / m.completed_requests) : 0.0;
    m.avg_latency_ms = (m.completed_requests > 0) ? (sum_lat / m.completed_requests) : 0.0;
    return m;
}

BatchRunMetrics run_static_batch_baseline(
    std::vector<InferenceRequest> requests,
    int32_t batch_size,
    LlamaModel& model,
    PagedKVCacheManager& kv_cache,
    Sampler& sampler) {
    sampler.reserve(model.config().vocab_size);
    batch_size = std::max<int32_t>(1, batch_size);
    const int32_t vocab_size = model.config().vocab_size;
    std::vector<float> logits(static_cast<std::size_t>(batch_size) * vocab_size);

    BatchRunMetrics m{};
    const auto t_start = std::chrono::steady_clock::now();
    double sum_ttft = 0.0;
    double sum_lat  = 0.0;

    std::size_t idx = 0;
    while (idx < requests.size()) {
        const std::size_t end = std::min(requests.size(), idx + static_cast<std::size_t>(batch_size));
        const std::size_t cur_bs = end - idx;
        int32_t max_gen_in_batch = 0;

        // Prefill all sequences in the fixed static batch
        for (std::size_t b = 0; b < cur_bs; ++b) {
            auto& req = requests[idx + b];
            max_gen_in_batch = std::max(max_gen_in_batch, req.max_new_tokens);
            kv_cache.allocate_sequence(req.req_id);
            model.forward_prefill(req.req_id, req.prompt_tokens, 0, kv_cache, logits.data());
            const int32_t tok = sampler.sample(logits.data(), vocab_size);
            req.generated_tokens.push_back(tok);
            req.ttft_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            if ((req.eos_token_id >= 0 && tok == req.eos_token_id) ||
                static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens) {
                req.finished = true;
            }
        }
        m.total_steps += 1;

        // Decode synchronously using Batched GEMM until the LONGEST sequence in the batch finishes
        std::vector<int32_t> batch_seq_ids;
        std::vector<int32_t> batch_tokens;
        std::vector<int32_t> batch_positions;
        std::vector<std::size_t> batch_offsets;
        batch_seq_ids.reserve(cur_bs);
        batch_tokens.reserve(cur_bs);
        batch_positions.reserve(cur_bs);
        batch_offsets.reserve(cur_bs);

        for (int32_t step = 1; step < max_gen_in_batch; ++step) {
            batch_seq_ids.clear();
            batch_tokens.clear();
            batch_positions.clear();
            batch_offsets.clear();

            for (std::size_t b = 0; b < cur_bs; ++b) {
                auto& req = requests[idx + b];
                const int32_t pos = static_cast<int32_t>(req.prompt_tokens.size() + req.generated_tokens.size()) - 1;
                if (pos + 1 < model.config().max_seq_len) {
                    batch_seq_ids.push_back(req.req_id);
                    batch_tokens.push_back(req.generated_tokens.back());
                    batch_positions.push_back(pos);
                    batch_offsets.push_back(b);
                } else {
                    req.finished = true;
                }
            }

            if (!batch_seq_ids.empty()) {
                model.forward_batch_decode(
                    batch_seq_ids, batch_tokens, batch_positions, kv_cache, logits.data());
                for (std::size_t k = 0; k < batch_seq_ids.size(); ++k) {
                    auto& req = requests[idx + batch_offsets[k]];
                    const int32_t next_tok = sampler.sample(
                        logits.data() + k * static_cast<std::size_t>(vocab_size), vocab_size);
                    if (!req.finished) {
                        req.generated_tokens.push_back(next_tok);
                        if ((req.eos_token_id >= 0 && next_tok == req.eos_token_id) ||
                            static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens) {
                            req.finished = true;
                        }
                    }
                }
            }
            m.total_steps += 1;
        }

        const double batch_done_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();

        // Release all sequences only when the entire static batch completes
        for (std::size_t b = 0; b < cur_bs; ++b) {
            auto& req = requests[idx + b];
            kv_cache.free_sequence(req.req_id);
            req.latency_ms = batch_done_ms;
            sum_ttft += req.ttft_ms;
            sum_lat  += req.latency_ms;
            m.total_generated_tokens += static_cast<int32_t>(req.generated_tokens.size());
            m.completed_requests += 1;
        }

        idx = end;
    }

    m.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    m.throughput_tok_s = (m.elapsed_ms > 0.0)
        ? (static_cast<double>(m.total_generated_tokens) * 1000.0 / m.elapsed_ms)
        : 0.0;
    m.avg_ttft_ms = (m.completed_requests > 0) ? (sum_ttft / m.completed_requests) : 0.0;
    m.avg_latency_ms = (m.completed_requests > 0) ? (sum_lat / m.completed_requests) : 0.0;
    return m;
}

} // namespace mini_infer
