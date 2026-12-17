#include "mini_infer/kernels.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mini_infer {

void rmsnorm_naive(float* out, const float* x, const float* weight, int32_t size, float eps) {
    float ss = 0.0f;
    for (int32_t i = 0; i < size; ++i) {
        ss += x[i] * x[i];
    }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(size) + eps);
    for (int32_t i = 0; i < size; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void softmax_naive(float* x, int32_t size) {
    if (size <= 0) {
        return;
    }
    float max_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < size; ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (int32_t i = 0; i < size; ++i) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }
    const float inv_sum = 1.0f / sum;
    for (int32_t i = 0; i < size; ++i) {
        x[i] *= inv_sum;
    }
}

void rope_naive(float* q, float* k, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, int32_t pos, float theta) {
    // Llama/Qwen half-split rotary embedding: pairs (i, i + half_dim)
    const int32_t half_dim = head_dim / 2;
    const float fpos = static_cast<float>(pos);
    for (int32_t i = 0; i < half_dim; ++i) {
        const float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        const float angle = fpos * freq;
        const float cos_val = std::cos(angle);
        const float sin_val = std::sin(angle);

        for (int32_t h = 0; h < n_heads; ++h) {
            float* qh = q + h * head_dim;
            const float q0 = qh[i];
            const float q1 = qh[i + half_dim];
            qh[i]            = q0 * cos_val - q1 * sin_val;
            qh[i + half_dim] = q0 * sin_val + q1 * cos_val;
        }
        for (int32_t h = 0; h < n_kv_heads; ++h) {
            float* kh = k + h * head_dim;
            const float k0 = kh[i];
            const float k1 = kh[i + half_dim];
            kh[i]            = k0 * cos_val - k1 * sin_val;
            kh[i + half_dim] = k0 * sin_val + k1 * cos_val;
        }
    }
}

void swiglu_naive(float* out, const float* gate, const float* up, int32_t size) {
    for (int32_t i = 0; i < size; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void gemv_fp32_naive(float* y, const float* W, const float* x, int32_t out_dim, int32_t in_dim) {
    for (int32_t r = 0; r < out_dim; ++r) {
        const float* row = W + static_cast<std::size_t>(r) * in_dim;
        float acc = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
}

void gemm_fp32_naive(float* C, const float* A, const float* W, int32_t M, int32_t N, int32_t K) {
    for (int32_t m = 0; m < M; ++m) {
        const float* a_row = A + static_cast<std::size_t>(m) * K;
        float* c_row = C + static_cast<std::size_t>(m) * N;
        for (int32_t n = 0; n < N; ++n) {
            const float* w_row = W + static_cast<std::size_t>(n) * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += a_row[k] * w_row[k];
            }
            c_row[n] = acc;
        }
    }
}

} // namespace mini_infer
