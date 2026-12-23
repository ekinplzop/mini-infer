#pragma once

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace mini_infer {

struct SamplerConfig {
    float    temperature = 0.0f; // 0.0f => greedy argmax
    int32_t  top_k       = 40;
    float    top_p       = 0.9f;
    uint32_t seed        = 42;
};

class Sampler {
public:
    explicit Sampler(SamplerConfig cfg = {}, int32_t reserve_vocab = 0);

    void reserve(int32_t vocab_size);
    void reserve_workspace(int32_t max_entries);
    int32_t sample(const float* logits, int32_t vocab_size);
    int32_t sample_with_config(
        const float* logits,
        int32_t vocab_size,
        const SamplerConfig& cfg,
        std::mt19937& rng);
    const SamplerConfig& config() const noexcept { return cfg_; }

private:
    SamplerConfig cfg_;
    std::mt19937 rng_;
    std::vector<std::pair<float, int32_t>> workspace_;
};

} // namespace mini_infer
