#include "mini_infer/scheduler.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace mini_infer {

ContinuousBatchScheduler::ContinuousBatchScheduler(int32_t max_num_seqs)
    : max_num_seqs_(std::max<int32_t>(1, max_num_seqs)) {}

void ContinuousBatchScheduler::submit(InferenceRequest req) {
    waiting_.push_back(std::move(req));
}

bool ContinuousBatchScheduler::has_pending() const noexcept {
    return !waiting_.empty() || !running_.empty();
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
        // Preempt most recently admitted (tail) sequence using recompute strategy
        InferenceRequest victim = std::move(running_.back());
        running_.pop_back();
        kv_cache.free_sequence(victim.req_id);
        victim.preemptions += 1;
        total_preemptions_ += 1;
        waiting_.push_front(std::move(victim));
    }

    if (!running_.empty()) {
        const int32_t B = static_cast<int32_t>(running_.size());
        if (logits_buf_.size() < static_cast<std::size_t>(B) * vocab_size) {
            logits_buf_.resize(static_cast<std::size_t>(B) * vocab_size);
        }

        std::vector<int32_t> batch_seq_ids(B);
        std::vector<int32_t> batch_tokens(B);
        std::vector<int32_t> batch_positions(B);
        for (int32_t b = 0; b < B; ++b) {
            const InferenceRequest& req = running_[b];
            batch_seq_ids[b] = req.req_id;
            batch_tokens[b] = req.generated_tokens.back();
            batch_positions[b] =
                static_cast<int32_t>(req.prompt_tokens.size() + req.generated_tokens.size()) - 1;
        }

        const bool ok = model.forward_batch_decode(
            batch_seq_ids, batch_tokens, batch_positions, kv_cache, logits_buf_.data());

        std::vector<InferenceRequest> surviving;
        surviving.reserve(B);
        for (int32_t b = 0; b < B; ++b) {
            InferenceRequest& req = running_[b];
            if (!ok) {
                kv_cache.free_sequence(req.req_id);
                req.finished = true;
                req.finish_step = current_step_;
                finished_.push_back(std::move(req));
                continue;
            }

            const float* req_logits = logits_buf_.data() + static_cast<std::size_t>(b) * vocab_size;
            const int32_t next_tok = sampler.sample(req_logits, vocab_size);
            req.generated_tokens.push_back(next_tok);

            const bool hit_eos = (req.eos_token_id >= 0 && next_tok == req.eos_token_id);
            const bool hit_max = (static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens);
            if (hit_eos || hit_max) {
                kv_cache.free_sequence(req.req_id);
                req.finished = true;
                req.finish_step = current_step_;
                finished_.push_back(std::move(req));
            } else {
                surviving.push_back(std::move(req));
            }
        }
        running_ = std::move(surviving);
    }

    // 2. Admission + Prefill phase for waiting requests (with Prefix Sharing fork when eligible)
    while (static_cast<int32_t>(running_.size()) < max_num_seqs_ && !waiting_.empty()) {
        InferenceRequest& front = waiting_.front();
        const int32_t prefix_len =
            static_cast<int32_t>(front.prompt_tokens.size() + front.generated_tokens.size());

        const int32_t shared_len = static_cast<int32_t>(shared_prefix_tokens_.size());
        bool can_fork_prefix = false;
        if (has_shared_prefix_ && kv_cache.has_sequence(prefix_seq_id_) &&
            shared_len > 0 && prefix_len > shared_len &&
            static_cast<int32_t>(front.prompt_tokens.size()) >= shared_len &&
            std::equal(shared_prefix_tokens_.begin(), shared_prefix_tokens_.end(), front.prompt_tokens.begin())) {
            can_fork_prefix = true;
        }

        const int32_t blocks_needed = can_fork_prefix
            ? std::max<int32_t>(0, ((prefix_len + blk_sz - 1) / blk_sz) - (shared_len / blk_sz))
            : std::max<int32_t>(1, (prefix_len + blk_sz - 1) / blk_sz);

        if (!kv_cache.can_allocate_blocks(blocks_needed)) {
            break;
        }

        InferenceRequest req = std::move(front);
        waiting_.pop_front();

        std::vector<int32_t> full_prefix;
        full_prefix.reserve(prefix_len);
        full_prefix.insert(full_prefix.end(), req.prompt_tokens.begin(), req.prompt_tokens.end());
        full_prefix.insert(full_prefix.end(), req.generated_tokens.begin(), req.generated_tokens.end());

        bool prefill_ok = false;
        if (can_fork_prefix && kv_cache.fork_sequence(prefix_seq_id_, req.req_id)) {
            std::vector<int32_t> delta_tokens(full_prefix.begin() + shared_len, full_prefix.end());
            prefill_ok = model.forward_prefill(
                req.req_id, delta_tokens, shared_len, kv_cache, logits_buf_.data());
        } else {
            kv_cache.allocate_sequence(req.req_id);
            prefill_ok = model.forward_prefill(
                req.req_id, full_prefix, 0, kv_cache, logits_buf_.data());
        }

        if (!prefill_ok) {
            kv_cache.free_sequence(req.req_id);
            req.finished = true;
            req.finish_step = current_step_;
            finished_.push_back(std::move(req));
            continue;
        }

        const int32_t next_tok = sampler.sample(logits_buf_.data(), vocab_size);
        req.generated_tokens.push_back(next_tok);
        if (req.first_token_step < 0) {
            req.first_token_step = current_step_;
        }

        const bool hit_eos = (req.eos_token_id >= 0 && next_tok == req.eos_token_id);
        const bool hit_max = (static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens);
        if (hit_eos || hit_max) {
            kv_cache.free_sequence(req.req_id);
            req.finished = true;
            req.finish_step = current_step_;
            finished_.push_back(std::move(req));
        } else {
            running_.push_back(std::move(req));
        }
    }

    current_step_ += 1;
}

BatchRunMetrics ContinuousBatchScheduler::run_all(
    std::vector<InferenceRequest> requests,
    LlamaModel& model,
    PagedKVCacheManager& kv_cache,
    Sampler& sampler) {
    sampler.reserve(model.config().vocab_size);
    waiting_.clear();
    running_.clear();
    finished_.clear();
    current_step_ = 0;
    total_preemptions_ = 0;

    for (auto& r : requests) {
        waiting_.push_back(std::move(r));
    }

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<double> step_end_ms;
    int32_t peak_used = 0;
    int32_t peak_saved = 0;
    double  peak_util = 0.0;

    while (has_pending()) {
        step(model, kv_cache, sampler);
        const KVTelemetry kv_tel = kv_cache.telemetry();
        peak_used  = std::max(peak_used, kv_tel.used_blocks);
        peak_saved = std::max(peak_saved, kv_tel.prefix_sharing_saved_blocks);
        peak_util  = std::max(peak_util, kv_tel.physical_utilization);

        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        step_end_ms.push_back(ms);

        // Safety guard against impossible single-request OOM loops
        if (current_step_ > 100000) {
            throw std::runtime_error("ContinuousBatchScheduler exceeded max step guard");
        }
    }

    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();

    BatchRunMetrics m{};
    m.completed_requests = static_cast<int32_t>(finished_.size());
    m.total_steps = current_step_;
    m.total_preemptions = total_preemptions_;
    m.peak_used_blocks = peak_used;
    m.peak_saved_blocks = peak_saved;
    m.peak_physical_utilization = peak_util;
    m.elapsed_ms = total_ms;

    double sum_ttft = 0.0;
    double sum_lat  = 0.0;
    for (auto& r : finished_) {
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
