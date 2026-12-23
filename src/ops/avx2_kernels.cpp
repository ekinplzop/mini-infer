#include "mini_infer/kernels.h"
#include "mini_infer/thread_pool.h"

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

    auto dot_row = [x, in_dim](const float* row) -> float {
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
        return sum;
    };

    const int32_t pairs = out_dim / 2;
    auto run_pairs = [&](int32_t b, int32_t e, int32_t) {
    for (int32_t p = b; p < e; ++p) {
        const int32_t r = p * 2;
        const float* row0 = W + static_cast<std::size_t>(r) * in_dim;
        const float* row1 = row0 + in_dim;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps();
        __m256 b1 = _mm256_setzero_ps();

        int32_t c = 0;
        for (; c + 16 <= in_dim; c += 16) {
            const __m256 vx0 = _mm256_loadu_ps(x + c);
            const __m256 vx1 = _mm256_loadu_ps(x + c + 8);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + c),     vx0, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + c + 8), vx1, a1);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + c),     vx0, b0);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + c + 8), vx1, b1);
        }
        a0 = _mm256_add_ps(a0, a1);
        b0 = _mm256_add_ps(b0, b1);
        for (; c + 8 <= in_dim; c += 8) {
            const __m256 vx = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row0 + c), vx, a0);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(row1 + c), vx, b0);
        }
        float s0 = hsum_avx2(a0);
        float s1 = hsum_avx2(b0);
        for (; c < in_dim; ++c) {
            const float xv = x[c];
            s0 += row0[c] * xv;
            s1 += row1[c] * xv;
        }
        y[r]     = s0;
        y[r + 1] = s1;
    }
    };
    if (use_omp) {
        const int32_t grain = std::max<int32_t>(1, pairs / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, pairs, grain, run_pairs);
    } else {
        run_pairs(0, pairs, 0);
    }

    if ((out_dim & 1) != 0) {
        const int32_t last = out_dim - 1;
        y[last] = dot_row(W + static_cast<std::size_t>(last) * in_dim);
    }
}

void gemv_fp32_qkv_avx2(
    float* q, float* k, float* v,
    const float* wq, const float* wk, const float* wv,
    const float* bq, const float* bk, const float* bv,
    const float* x, int32_t dim, int32_t kv_dim) {
    const int32_t total_rows = dim + 2 * kv_dim;
    const bool use_omp = (static_cast<int64_t>(total_rows) * dim) >= 32768;

    auto run_qkv = [&](int32_t b, int32_t e, int32_t) {
    for (int32_t idx = b; idx < e; ++idx) {
        const float* row = nullptr;
        float* dst = nullptr;
        float bias_val = 0.0f;
        if (idx < dim) {
            row = wq + static_cast<std::size_t>(idx) * dim;
            dst = q + idx;
            if (bq) bias_val = bq[idx];
        } else if (idx < dim + kv_dim) {
            const int32_t r = idx - dim;
            row = wk + static_cast<std::size_t>(r) * dim;
            dst = k + r;
            if (bk) bias_val = bk[r];
        } else {
            const int32_t r = idx - dim - kv_dim;
            row = wv + static_cast<std::size_t>(r) * dim;
            dst = v + r;
            if (bv) bias_val = bv[r];
        }

        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 16 <= dim; c += 16) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c),     _mm256_loadu_ps(x + c),     acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 8), _mm256_loadu_ps(x + c + 8), acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        for (; c + 8 <= dim; c += 8) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(x + c), acc0);
        }
        float sum = hsum_avx2(acc0);
        for (; c < dim; ++c) {
            sum += row[c] * x[c];
        }
        *dst = sum + bias_val;
    }
    };
    if (use_omp) {
        const int32_t grain = std::max<int32_t>(1, total_rows / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, total_rows, grain, run_qkv);
    } else {
        run_qkv(0, total_rows, 0);
    }
}

void gemv_fp32_gate_up_swiglu_avx2(
    float* out, const float* w_gate, const float* w_up,
    const float* x, int32_t hidden_dim, int32_t dim) {
    const bool use_omp = (static_cast<int64_t>(hidden_dim) * dim) >= 16384;

    auto run_mlp = [&](int32_t b, int32_t e, int32_t) {
    for (int32_t r = b; r < e; ++r) {
        const float* rg = w_gate + static_cast<std::size_t>(r) * dim;
        const float* ru = w_up   + static_cast<std::size_t>(r) * dim;
        __m256 ag0 = _mm256_setzero_ps();
        __m256 ag1 = _mm256_setzero_ps();
        __m256 au0 = _mm256_setzero_ps();
        __m256 au1 = _mm256_setzero_ps();

        int32_t c = 0;
        for (; c + 16 <= dim; c += 16) {
            const __m256 vx0 = _mm256_loadu_ps(x + c);
            const __m256 vx1 = _mm256_loadu_ps(x + c + 8);
            ag0 = _mm256_fmadd_ps(_mm256_loadu_ps(rg + c),     vx0, ag0);
            ag1 = _mm256_fmadd_ps(_mm256_loadu_ps(rg + c + 8), vx1, ag1);
            au0 = _mm256_fmadd_ps(_mm256_loadu_ps(ru + c),     vx0, au0);
            au1 = _mm256_fmadd_ps(_mm256_loadu_ps(ru + c + 8), vx1, au1);
        }
        ag0 = _mm256_add_ps(ag0, ag1);
        au0 = _mm256_add_ps(au0, au1);
        for (; c + 8 <= dim; c += 8) {
            const __m256 vx = _mm256_loadu_ps(x + c);
            ag0 = _mm256_fmadd_ps(_mm256_loadu_ps(rg + c), vx, ag0);
            au0 = _mm256_fmadd_ps(_mm256_loadu_ps(ru + c), vx, au0);
        }
        float sg = hsum_avx2(ag0);
        float su = hsum_avx2(au0);
        for (; c < dim; ++c) {
            const float xv = x[c];
            sg += rg[c] * xv;
            su += ru[c] * xv;
        }
        const float silu = sg / (1.0f + std::exp(-sg));
        out[r] = silu * su;
    }
    };
    if (use_omp) {
        const int32_t grain = std::max<int32_t>(1, hidden_dim / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, hidden_dim, grain, run_mlp);
    } else {
        run_mlp(0, hidden_dim, 0);
    }
}

namespace {

template <int kRows>
inline void fp32_gemm_tile(
    float* C,
    const float* A,
    const float* W,
    int32_t m0,
    int32_t n0,
    int32_t n1,
    int32_t N,
    int32_t K) {
    const float* a_ptrs[kRows];
    float* c_ptrs[kRows];
    for (int i = 0; i < kRows; ++i) {
        a_ptrs[i] = A + static_cast<std::size_t>(m0 + i) * K;
        c_ptrs[i] = C + static_cast<std::size_t>(m0 + i) * N;
    }

    for (int32_t n = n0; n < n1; ++n) {
        const float* w = W + static_cast<std::size_t>(n) * K;
        __m256 acc[kRows];
        for (int i = 0; i < kRows; ++i) {
            acc[i] = _mm256_setzero_ps();
        }

        int32_t k = 0;
        for (; k + 8 <= K; k += 8) {
            const __m256 vw = _mm256_loadu_ps(w + k);
            for (int i = 0; i < kRows; ++i) {
                acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptrs[i] + k), vw, acc[i]);
            }
        }

        float sums[kRows];
        for (int i = 0; i < kRows; ++i) {
            sums[i] = hsum_avx2(acc[i]);
        }
        for (; k < K; ++k) {
            const float wv = w[k];
            for (int i = 0; i < kRows; ++i) {
                sums[i] += a_ptrs[i][k] * wv;
            }
        }
        for (int i = 0; i < kRows; ++i) {
            c_ptrs[i][n] = sums[i];
        }
    }
}

inline void dispatch_fp32_gemm_tile(
    float* C,
    const float* A,
    const float* W,
    int32_t m0,
    int32_t m_cnt,
    int32_t n0,
    int32_t n1,
    int32_t N,
    int32_t K) {
    switch (m_cnt) {
        case 4: fp32_gemm_tile<4>(C, A, W, m0, n0, n1, N, K); break;
        case 3: fp32_gemm_tile<3>(C, A, W, m0, n0, n1, N, K); break;
        case 2: fp32_gemm_tile<2>(C, A, W, m0, n0, n1, N, K); break;
        case 1: fp32_gemm_tile<1>(C, A, W, m0, n0, n1, N, K); break;
        default: break;
    }
}

} // namespace

void gemm_fp32_avx2(float* C, const float* A, const float* W, int32_t M, int32_t N, int32_t K) {
    // C[M, N] = A[M, K] * W[N, K]^T
    // nb-outer tiling: each thread reuses W[n0..n1] in cache across all mb blocks (single weight read per step).
    const bool use_omp = (static_cast<int64_t>(M) * N * K) >= 32768;
    constexpr int32_t kTileN = 16;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t n_blocks = (N + kTileN - 1) / kTileN;

    if (n_blocks < 16 && m_blocks >= 4) {
        const int32_t total_tiles = m_blocks * n_blocks;
        const int32_t grain = std::max<int32_t>(1, total_tiles / 64);
        auto run_2d = [&](int32_t b, int32_t e, int32_t) {
            for (int32_t tile = b; tile < e; ++tile) {
                const int32_t nb = tile / m_blocks;
                const int32_t mb = tile % m_blocks;
                const int32_t m0 = mb * 4;
                const int32_t n0 = nb * kTileN;
                const int32_t n1 = std::min(N, n0 + kTileN);
                dispatch_fp32_gemm_tile(C, A, W, m0, std::min(4, M - m0), n0, n1, N, K);
            }
        };
        if (use_omp) {
            ThreadPool::global().parallel_for_1d(0, total_tiles, grain, run_2d);
        } else {
            run_2d(0, total_tiles, 0);
        }
        return;
    }

    const int32_t grain = std::max<int32_t>(1, n_blocks / 64);
    auto run_nb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t nb = b; nb < e; ++nb) {
            const int32_t n0 = nb * kTileN;
            const int32_t n1 = std::min(N, n0 + kTileN);
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const int32_t m0 = mb * 4;
                dispatch_fp32_gemm_tile(C, A, W, m0, std::min(4, M - m0), n0, n1, N, K);
            }
        }
    };
    if (use_omp) {
        ThreadPool::global().parallel_for_1d(0, n_blocks, grain, run_nb);
    } else {
        run_nb(0, n_blocks, 0);
    }
}

} // namespace mini_infer
