#include "mini_infer/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

namespace mini_infer {

Sampler::Sampler(SamplerConfig cfg)
    : cfg_(cfg), rng_(cfg.seed) {}

int32_t Sampler::sample(const float* logits, int32_t vocab_size) {
    if (vocab_size <= 0) {
        return 0;
    }
    if (cfg_.temperature <= 0.0f) {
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

    std::vector<std::pair<float, int32_t>> probs(vocab_size);
    float max_logit = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }

    const float inv_temp = 1.0f / cfg_.temperature;
    for (int32_t i = 0; i < vocab_size; ++i) {
        probs[i] = {std::exp((logits[i] - max_logit) * inv_temp), i};
    }

    int32_t k = vocab_size;
    if (cfg_.top_k > 0 && cfg_.top_k < vocab_size) {
        k = cfg_.top_k;
        std::partial_sort(
            probs.begin(),
            probs.begin() + k,
            probs.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        probs.resize(k);
    } else {
        std::sort(
            probs.begin(),
            probs.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    double sum = 0.0;
    for (const auto& p : probs) {
        sum += static_cast<double>(p.first);
    }
    if (sum <= 0.0) {
        return probs.front().second;
    }
    for (auto& p : probs) {
        p.first = static_cast<float>(static_cast<double>(p.first) / sum);
    }

    // Top-P (Nucleus) filtering
    if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
        float cum = 0.0f;
        std::size_t cutoff = probs.size();
        for (std::size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i].first;
            if (cum >= cfg_.top_p) {
                cutoff = i + 1;
                break;
            }
        }
        probs.resize(cutoff);
        float renorm = 0.0f;
        for (const auto& p : probs) {
            renorm += p.first;
        }
        if (renorm > 0.0f) {
            for (auto& p : probs) {
                p.first /= renorm;
            }
        }
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(rng_);
    float cdf = 0.0f;
    for (const auto& p : probs) {
        cdf += p.first;
        if (r <= cdf) {
            return p.second;
        }
    }
    return probs.back().second;
}

} // namespace mini_infer
