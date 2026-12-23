#include "mini_infer/sampler.h"

#include <algorithm>
#include <cmath>

namespace mini_infer {

Sampler::Sampler(SamplerConfig cfg, int32_t reserve_vocab)
    : cfg_(cfg), rng_(cfg.seed) {
    if (reserve_vocab > 0) {
        reserve(reserve_vocab);
    }
}

void Sampler::reserve(int32_t vocab_size) {
    if (vocab_size <= 0) return;
    if (cfg_.temperature <= 0.0f) return;
    const std::size_t needed = (cfg_.top_k > 0 && cfg_.top_k < vocab_size)
        ? static_cast<std::size_t>(cfg_.top_k)
        : static_cast<std::size_t>(vocab_size);
    if (workspace_.capacity() < needed) {
        workspace_.reserve(needed);
    }
}

void Sampler::reserve_workspace(int32_t max_entries) {
    if (max_entries <= 0) return;
    if (workspace_.capacity() < static_cast<std::size_t>(max_entries)) {
        workspace_.reserve(static_cast<std::size_t>(max_entries));
    }
}

int32_t Sampler::sample(const float* logits, int32_t vocab_size) {
    return sample_with_config(logits, vocab_size, cfg_, rng_);
}

int32_t Sampler::sample_with_config(
    const float* logits,
    int32_t vocab_size,
    const SamplerConfig& cfg,
    std::mt19937& rng) {
    if (vocab_size <= 0) {
        return 0;
    }
    if (cfg.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    const bool use_topk_heap = (cfg.top_k > 0 && cfg.top_k < vocab_size);
    const auto desc_cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    int32_t k = vocab_size;
    if (use_topk_heap) {
        // Maintain a min-heap of size k on raw logits (exp is monotonic) -> avoids O(V) exp() calls!
        k = cfg.top_k;
        workspace_.resize(static_cast<std::size_t>(k));
        for (int32_t i = 0; i < k; ++i) {
            workspace_[i] = {logits[i], i};
        }
        const auto min_heap_cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        std::make_heap(workspace_.begin(), workspace_.end(), min_heap_cmp);
        for (int32_t i = k; i < vocab_size; ++i) {
            if (logits[i] > workspace_[0].first) {
                std::pop_heap(workspace_.begin(), workspace_.end(), min_heap_cmp);
                workspace_[k - 1] = {logits[i], i};
                std::push_heap(workspace_.begin(), workspace_.end(), min_heap_cmp);
            }
        }
        std::sort(workspace_.begin(), workspace_.end(), desc_cmp);
    } else {
        workspace_.resize(static_cast<std::size_t>(vocab_size));
        for (int32_t i = 0; i < vocab_size; ++i) {
            workspace_[i] = {logits[i], i};
        }
        std::sort(workspace_.begin(), workspace_.end(), desc_cmp);
    }

    const float max_logit = workspace_[0].first;
    const float inv_temp = 1.0f / cfg.temperature;

    double sum = 0.0;
    for (int32_t i = 0; i < k; ++i) {
        const float p = std::exp((workspace_[i].first - max_logit) * inv_temp);
        workspace_[i].first = p;
        sum += static_cast<double>(p);
    }
    if (sum <= 0.0) {
        return workspace_[0].second;
    }
    const double inv_sum = 1.0 / sum;
    for (int32_t i = 0; i < k; ++i) {
        workspace_[i].first = static_cast<float>(static_cast<double>(workspace_[i].first) * inv_sum);
    }

    // Top-P (Nucleus) filtering
    int32_t active = k;
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        float cum = 0.0f;
        for (int32_t i = 0; i < k; ++i) {
            cum += workspace_[i].first;
            if (cum >= cfg.top_p) {
                active = i + 1;
                break;
            }
        }
        float renorm = 0.0f;
        for (int32_t i = 0; i < active; ++i) {
            renorm += workspace_[i].first;
        }
        if (renorm > 0.0f) {
            const float inv_renorm = 1.0f / renorm;
            for (int32_t i = 0; i < active; ++i) {
                workspace_[i].first *= inv_renorm;
            }
        }
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(rng);
    float cdf = 0.0f;
    for (int32_t i = 0; i < active; ++i) {
        cdf += workspace_[i].first;
        if (r <= cdf) {
            return workspace_[i].second;
        }
    }
    return workspace_[active - 1].second;
}

} // namespace mini_infer
