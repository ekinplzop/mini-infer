#include "mini_infer/kernels.h"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <omp.h>

namespace mini_infer {

namespace {

inline float hsum_avx2(__m256 v) {
    __m128 low  = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    low = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(low);
    __m128 sums = _mm_add_ps(low, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline float hmax_avx2(__m256 v) {
    __m128 low  = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    low = _mm_max_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(low);
    __m128 maxs = _mm_max_ps(low, shuf);
    shuf = _mm_movehl_ps(shuf, maxs);
    maxs = _mm_max_ss(maxs, shuf);
    return _mm_cvtss_f32(maxs);
}

} // namespace

void rmsnorm_avx2(float* out, const float* x, const float* weight, int32_t size, float eps) {
    __m256 sum_vec = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        sum_vec = _mm256_fmadd_ps(vx, vx, sum_vec);
    }
    float ss = hsum_avx2(sum_vec);
    for (; i < size; ++i) {
        ss += x[i] * x[i];
    }

    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(size) + eps);
    const __m256 v_inv_rms = _mm256_set1_ps(inv_rms);

    i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(weight + i);
        __m256 res = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv_rms), vw);
        _mm256_storeu_ps(out + i, res);
    }
    for (; i < size; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void softmax_avx2(float* x, int32_t size) {
    if (size <= 0) {
        return;
    }

    int32_t i = 0;
    float max_val = -std::numeric_limits<float>::infinity();
    if (size >= 8) {
        __m256 vmax = _mm256_loadu_ps(x);
        for (i = 8; i + 8 <= size; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
        }
        max_val = hmax_avx2(vmax);
    }
    for (; i < size; ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    float sum = 0.0f;
    for (int32_t j = 0; j < size; ++j) {
        x[j] = std::exp(x[j] - max_val);
        sum += x[j];
    }

    const float inv_sum = 1.0f / sum;
    const __m256 v_inv_sum = _mm256_set1_ps(inv_sum);
    i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(vx, v_inv_sum));
    }
    for (; i < size; ++i) {
        x[i] *= inv_sum;
    }
}

void rope_avx2(float* q, float* k, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, int32_t pos, float theta) {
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

void rope_apply_cached(
    float* q,
    float* k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    const float* cos_row,
    const float* sin_row) {
    const int32_t half_dim = head_dim / 2;

    for (int32_t h = 0; h < n_heads; ++h) {
        float* qh = q + h * head_dim;
        int32_t i = 0;
        for (; i + 8 <= half_dim; i += 8) {
            const __m256 q0 = _mm256_loadu_ps(qh + i);
            const __m256 q1 = _mm256_loadu_ps(qh + i + half_dim);
            const __m256 c  = _mm256_loadu_ps(cos_row + i);
            const __m256 s  = _mm256_loadu_ps(sin_row + i);
            const __m256 out0 = _mm256_fmsub_ps(q0, c, _mm256_mul_ps(q1, s));
            const __m256 out1 = _mm256_fmadd_ps(q0, s, _mm256_mul_ps(q1, c));
            _mm256_storeu_ps(qh + i, out0);
            _mm256_storeu_ps(qh + i + half_dim, out1);
        }
        for (; i < half_dim; ++i) {
            const float q0 = qh[i];
            const float q1 = qh[i + half_dim];
            const float c = cos_row[i];
            const float s = sin_row[i];
            qh[i]            = q0 * c - q1 * s;
            qh[i + half_dim] = q0 * s + q1 * c;
        }
    }

    for (int32_t h = 0; h < n_kv_heads; ++h) {
        float* kh = k + h * head_dim;
        int32_t i = 0;
        for (; i + 8 <= half_dim; i += 8) {
            const __m256 k0 = _mm256_loadu_ps(kh + i);
            const __m256 k1 = _mm256_loadu_ps(kh + i + half_dim);
            const __m256 c  = _mm256_loadu_ps(cos_row + i);
            const __m256 s  = _mm256_loadu_ps(sin_row + i);
            const __m256 out0 = _mm256_fmsub_ps(k0, c, _mm256_mul_ps(k1, s));
            const __m256 out1 = _mm256_fmadd_ps(k0, s, _mm256_mul_ps(k1, c));
            _mm256_storeu_ps(kh + i, out0);
            _mm256_storeu_ps(kh + i + half_dim, out1);
        }
        for (; i < half_dim; ++i) {
            const float k0 = kh[i];
            const float k1 = kh[i + half_dim];
            const float c = cos_row[i];
            const float s = sin_row[i];
            kh[i]            = k0 * c - k1 * s;
            kh[i + half_dim] = k0 * s + k1 * c;
        }
    }
}

void swiglu_avx2(float* out, const float* gate, const float* up, int32_t size) {
    // Fast scalar+vector fused pass; std::exp dominates over simple arithmetic when small,
    // use fast polynomial exp or scalar exp + AVX2 vector multiply.
    for (int32_t i = 0; i < size; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void gemv_fp32_avx2(float* y, const float* W, const float* x, int32_t out_dim, int32_t in_dim) {
    const bool use_omp = (static_cast<int64_t>(out_dim) * in_dim) >= 32768;

#pragma omp parallel for schedule(static) if (use_omp)
    for (int32_t r = 0; r < out_dim; ++r) {
        const float* row = W + static_cast<std::size_t>(r) * in_dim;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        int32_t c = 0;
        for (; c + 32 <= in_dim; c += 32) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c),      _mm256_loadu_ps(x + c),      acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 8),  _mm256_loadu_ps(x + c + 8),  acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 16), _mm256_loadu_ps(x + c + 16), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 24), _mm256_loadu_ps(x + c + 24), acc3);
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; c + 8 <= in_dim; c += 8) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(x + c), acc0);
        }
        float sum = hsum_avx2(acc0);
        for (; c < in_dim; ++c) {
            sum += row[c] * x[c];
        }
        y[r] = sum;
    }
}

void gemm_fp32_avx2(float* C, const float* A, const float* W, int32_t M, int32_t N, int32_t K) {
    // C[M, N] = A[M, K] * W[N, K]^T
    // When M is small (e.g. prompt prefill M=16..31), parallelize across N so all CPU cores stay busy.
    const bool use_omp = (static_cast<int64_t>(M) * N * K) >= 65536;
    const int32_t m_blocks = (M + 3) / 4;

    if (m_blocks < 8) {
#pragma omp parallel for schedule(static) if (use_omp)
        for (int32_t n = 0; n < N; ++n) {
            const float* w = W + static_cast<std::size_t>(n) * K;
            for (int32_t m = 0; m < M; ++m) {
                const float* a_row = A + static_cast<std::size_t>(m) * K;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                int32_t k = 0;
                for (; k + 16 <= K; k += 16) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k),     _mm256_loadu_ps(w + k),     acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k + 8), _mm256_loadu_ps(w + k + 8), acc1);
                }
                acc0 = _mm256_add_ps(acc0, acc1);
                for (; k + 8 <= K; k += 8) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k), _mm256_loadu_ps(w + k), acc0);
                }
                float s = hsum_avx2(acc0);
                for (; k < K; ++k) {
                    s += a_row[k] * w[k];
                }
                C[static_cast<std::size_t>(m) * N + n] = s;
            }
        }
        return;
    }

#pragma omp parallel for schedule(static) if (use_omp)
    for (int32_t mb = 0; mb < m_blocks; ++mb) {
        const int32_t m0 = mb * 4;
        const int32_t m_cnt = std::min(4, M - m0);
        if (m_cnt == 4) {
            const float* a0 = A + static_cast<std::size_t>(m0) * K;
            const float* a1 = a0 + K;
            const float* a2 = a1 + K;
            const float* a3 = a2 + K;
            float* c0 = C + static_cast<std::size_t>(m0) * N;
            float* c1 = c0 + N;
            float* c2 = c1 + N;
            float* c3 = c2 + N;

            for (int32_t n = 0; n < N; ++n) {
                const float* w = W + static_cast<std::size_t>(n) * K;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();

                int32_t k = 0;
                for (; k + 8 <= K; k += 8) {
                    __m256 vw = _mm256_loadu_ps(w + k);
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vw, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vw, acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vw, acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), vw, acc3);
                }
                float s0 = hsum_avx2(acc0);
                float s1 = hsum_avx2(acc1);
                float s2 = hsum_avx2(acc2);
                float s3 = hsum_avx2(acc3);
                for (; k < K; ++k) {
                    const float wv = w[k];
                    s0 += a0[k] * wv;
                    s1 += a1[k] * wv;
                    s2 += a2[k] * wv;
                    s3 += a3[k] * wv;
                }
                c0[n] = s0;
                c1[n] = s1;
                c2[n] = s2;
                c3[n] = s3;
            }
        } else {
            for (int32_t m = m0; m < M; ++m) {
                const float* a_row = A + static_cast<std::size_t>(m) * K;
                float* c_row = C + static_cast<std::size_t>(m) * N;
                for (int32_t n = 0; n < N; ++n) {
                    const float* w_row = W + static_cast<std::size_t>(n) * K;
                    __m256 acc = _mm256_setzero_ps();
                    int32_t k = 0;
                    for (; k + 8 <= K; k += 8) {
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a_row + k), _mm256_loadu_ps(w_row + k), acc);
                    }
                    float s = hsum_avx2(acc);
                    for (; k < K; ++k) {
                        s += a_row[k] * w_row[k];
                    }
                    c_row[n] = s;
                }
            }
        }
    }
}

} // namespace mini_infer
