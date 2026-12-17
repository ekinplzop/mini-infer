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

void ContinuousBatchScheduler::step(LlamaModel& model, PagedKVCacheManager& kv_cache, Sampler& sampler) {
    const int32_t vocab_size = model.config().vocab_size;
    if (static_cast<int32_t>(logits_buf_.size()) != vocab_size) {
        logits_buf_.resize(vocab_size);
    }

    const int32_t blk_sz = kv_cache.block_size();
    const std::size_t existing_running = running_.size();

    // 1. Decode phase for requests already active at the start of this step
    std::vector<bool> keep_running(existing_running, true);
    for (std::size_t i = 0; i < existing_running; ++i) {
        if (!keep_running[i]) {
            continue;
        }
        InferenceRequest& req = running_[i];
        const int32_t needed = kv_cache.blocks_needed_for_next_token(req.req_id);

        // Preempt lowest-priority (most recently admitted) running sequence if KV blocks are exhausted
        while (!kv_cache.can_allocate_blocks(needed)) {
            int32_t victim_idx = -1;
            for (int32_t j = static_cast<int32_t>(existing_running) - 1; j >= 0; --j) {
                if (keep_running[j] && static_cast<std::size_t>(j) != i) {
                    victim_idx = j;
                    break;
                }
            }
            if (victim_idx < 0) {
                // Only current sequence remains and still cannot fit
                victim_idx = static_cast<int32_t>(i);
            }
            InferenceRequest& victim = running_[victim_idx];
            kv_cache.free_sequence(victim.req_id);
            victim.preemptions += 1;
            total_preemptions_ += 1;
            keep_running[victim_idx] = false;
            waiting_.push_front(std::move(victim));
            if (static_cast<std::size_t>(victim_idx) == i) {
                break;
            }
        }

        if (!keep_running[i]) {
            continue;
        }

        const int32_t last_token = req.generated_tokens.back();
        const int32_t pos = static_cast<int32_t>(req.prompt_tokens.size() + req.generated_tokens.size()) - 1;
        if (!model.forward_token(req.req_id, last_token, pos, kv_cache, logits_buf_.data())) {
            kv_cache.free_sequence(req.req_id);
            req.finished = true;
            req.finish_step = current_step_;
            keep_running[i] = false;
            finished_.push_back(std::move(req));
            continue;
        }

        const int32_t next_tok = sampler.sample(logits_buf_.data(), vocab_size);
        req.generated_tokens.push_back(next_tok);

        const bool hit_eos = (req.eos_token_id >= 0 && next_tok == req.eos_token_id);
        const bool hit_max = (static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens);
        if (hit_eos || hit_max) {
            kv_cache.free_sequence(req.req_id);
            req.finished = true;
            req.finish_step = current_step_;
            keep_running[i] = false;
            finished_.push_back(std::move(req));
        }
    }

    // Compact surviving running requests
    {
        std::vector<InferenceRequest> compacted;
        compacted.reserve(running_.size());
        for (std::size_t i = 0; i < existing_running; ++i) {
            if (keep_running[i]) {
                compacted.push_back(std::move(running_[i]));
            }
        }
        running_ = std::move(compacted);
    }

    // 2. Admission + Prefill phase for waiting requests
    while (static_cast<int32_t>(running_.size()) < max_num_seqs_ && !waiting_.empty()) {
        InferenceRequest& front = waiting_.front();
        const int32_t prefix_len = static_cast<int32_t>(front.prompt_tokens.size() + front.generated_tokens.size());
        const int32_t blocks_needed = std::max<int32_t>(1, (prefix_len + blk_sz - 1) / blk_sz);

        if (!kv_cache.can_allocate_blocks(blocks_needed)) {
            break;
        }

        InferenceRequest req = std::move(front);
        waiting_.pop_front();

        std::vector<int32_t> full_prefix;
        full_prefix.reserve(prefix_len);
        full_prefix.insert(full_prefix.end(), req.prompt_tokens.begin(), req.prompt_tokens.end());
        full_prefix.insert(full_prefix.end(), req.generated_tokens.begin(), req.generated_tokens.end());

        kv_cache.allocate_sequence(req.req_id);
        if (!model.forward_prefill(req.req_id, full_prefix, 0, kv_cache, logits_buf_.data())) {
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

    while (has_pending()) {
        step(model, kv_cache, sampler);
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
    std::vector<float> logits(vocab_size);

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
            if (static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens) {
                req.finished = true;
            }
        }
        m.total_steps += 1;

        // Decode synchronously until the LONGEST sequence in the batch finishes (head-of-line blocking)
        for (int32_t step = 1; step < max_gen_in_batch; ++step) {
            for (std::size_t b = 0; b < cur_bs; ++b) {
                auto& req = requests[idx + b];
                // Static batching still executes padded step slots for the whole batch until max_gen_in_batch
                const int32_t tok_in = req.generated_tokens.back();
                const int32_t pos = static_cast<int32_t>(req.prompt_tokens.size() + req.generated_tokens.size()) - 1;
                if (pos + 1 < model.config().max_seq_len) {
                    model.forward_token(req.req_id, tok_in, pos, kv_cache, logits.data());
                    const int32_t next_tok = sampler.sample(logits.data(), vocab_size);
                    if (!req.finished) {
                        req.generated_tokens.push_back(next_tok);
                        if (static_cast<int32_t>(req.generated_tokens.size()) >= req.max_new_tokens) {
                            req.finished = true;
                        }
                    }
                } else {
                    req.finished = true;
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
