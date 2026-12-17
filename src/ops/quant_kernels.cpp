#include "mini_infer/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace mini_infer {

namespace {

inline float hsum_avx2_q(__m256 v) {
    __m128 low  = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    low = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(low);
    __m128 sums = _mm_add_ps(low, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline int8_t clamp_i8_127(float val) {
    int32_t iv = static_cast<int32_t>(std::lround(val));
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return static_cast<int8_t>(iv);
}

} // namespace

QuantizedMatrixQ8 quantize_fp32_to_q8_0(const float* W, int32_t out_dim, int32_t in_dim, QuantStats* stats) {
    QuantizedMatrixQ8 qm;
    qm.out_dim        = out_dim;
    qm.in_dim         = in_dim;
    qm.padded_in_dim  = ((in_dim + kQ8GroupSize - 1) / kQ8GroupSize) * kQ8GroupSize;
    qm.groups_per_row = qm.padded_in_dim / kQ8GroupSize;

    const std::size_t total_qs = static_cast<std::size_t>(out_dim) * qm.padded_in_dim;
    const std::size_t total_sc = static_cast<std::size_t>(out_dim) * qm.groups_per_row;
    qm.qs     = make_aligned_array<int8_t>(total_qs);
    qm.scales = make_aligned_array<float>(total_sc);
    std::memset(qm.qs.get(), 0, total_qs);

    double sq_err = 0.0;
    double dot_orig_deq = 0.0;
    double norm_orig = 0.0;
    double norm_deq  = 0.0;

    for (int32_t r = 0; r < out_dim; ++r) {
        const float* src = W + static_cast<std::size_t>(r) * in_dim;
        int8_t* dst_q    = qm.qs.get() + static_cast<std::size_t>(r) * qm.padded_in_dim;
        float*  dst_s    = qm.scales.get() + static_cast<std::size_t>(r) * qm.groups_per_row;

        for (int32_t g = 0; g < qm.groups_per_row; ++g) {
            const int32_t c_start = g * kQ8GroupSize;
            const int32_t c_end   = std::min(c_start + kQ8GroupSize, in_dim);

            float max_abs = 0.0f;
            for (int32_t c = c_start; c < c_end; ++c) {
                float av = std::fabs(src[c]);
                if (av > max_abs) max_abs = av;
            }

            const float scale     = max_abs / 127.0f;
            const float inv_scale = (scale > 0.0f) ? (127.0f / max_abs) : 0.0f;
            dst_s[g] = scale;

            for (int32_t c = c_start; c < c_end; ++c) {
                const int8_t qv = clamp_i8_127(src[c] * inv_scale);
                dst_q[c] = qv;
                if (stats) {
                    const float deq = static_cast<float>(qv) * scale;
                    const double orig = static_cast<double>(src[c]);
                    const double diff = orig - static_cast<double>(deq);
                    sq_err += diff * diff;
                    dot_orig_deq += orig * static_cast<double>(deq);
                    norm_orig += orig * orig;
                    norm_deq  += static_cast<double>(deq) * static_cast<double>(deq);
                }
            }
        }
    }

    if (stats) {
        const double total_elems = static_cast<double>(out_dim) * in_dim;
        stats->mse = (total_elems > 0.0) ? (sq_err / total_elems) : 0.0;
        const double denom = std::sqrt(norm_orig) * std::sqrt(norm_deq);
        stats->cosine_sim = (denom > 0.0) ? (dot_orig_deq / denom) : 1.0;
        stats->compression_ratio = static_cast<double>(qm.fp32_bytes()) / static_cast<double>(qm.memory_bytes());
    }

    return qm;
}

void quantize_vec_q8_0(const float* x, int32_t dim, int8_t* out_qs, float* out_scales) {
    const int32_t num_groups = (dim + kQ8GroupSize - 1) / kQ8GroupSize;
    for (int32_t g = 0; g < num_groups; ++g) {
        const int32_t start = g * kQ8GroupSize;
        const int32_t end   = std::min(start + kQ8GroupSize, dim);

        float max_abs = 0.0f;
        for (int32_t i = start; i < end; ++i) {
            const float av = std::fabs(x[i]);
            if (av > max_abs) max_abs = av;
        }
        const float scale     = max_abs / 127.0f;
        const float inv_scale = (scale > 0.0f) ? (127.0f / max_abs) : 0.0f;
        out_scales[g] = scale;

        for (int32_t i = start; i < end; ++i) {
            out_qs[i] = clamp_i8_127(x[i] * inv_scale);
        }
        for (int32_t i = end; i < start + kQ8GroupSize; ++i) {
            out_qs[i] = 0;
        }
    }
}

void quantize_vec_q8_0_avx2(const float* x, int32_t dim, int8_t* out_qs, float* out_scales) {
    const int32_t full_groups = dim / kQ8GroupSize;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));

    for (int32_t g = 0; g < full_groups; ++g) {
        const float* src = x + g * kQ8GroupSize;
        __m256 v0 = _mm256_loadu_ps(src);
        __m256 v1 = _mm256_loadu_ps(src + 8);
        __m256 v2 = _mm256_loadu_ps(src + 16);
        __m256 v3 = _mm256_loadu_ps(src + 24);

        __m256 m = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
            _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask)));

        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehdup_ps(m128));
        m128 = _mm_max_ss(m128, _mm_movehl_ps(m128, m128));
        const float max_abs = _mm_cvtss_f32(m128);

        const float scale     = max_abs / 127.0f;
        const float inv_scale = (scale > 0.0f) ? (127.0f / max_abs) : 0.0f;
        out_scales[g] = scale;

        const __m256 v_inv = _mm256_set1_ps(inv_scale);
        const __m256i vmax = _mm256_set1_epi32(127);
        const __m256i vmin = _mm256_set1_epi32(-127);

        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, v_inv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, v_inv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, v_inv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, v_inv));

        i0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i0));
        i1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i1));
        i2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i2));
        i3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, i3));

        // Pack 4x8 int32 -> 32 int8 (cross-lane aware)
        __m256i p01 = _mm256_packs_epi32(i0, i1); // lane0: i0[0..3],i1[0..3] | lane1: i0[4..7],i1[4..7]
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i p0123 = _mm256_packs_epi16(p01, p23);
        // Fix lane permutation from packs_epi32 + packs_epi16:
        // Correct element order across 4-byte chunks: [0, 4, 1, 5, 2, 6, 3, 7] -> permutevar8x32
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        p0123 = _mm256_permutevar8x32_epi32(p0123, perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_qs + g * kQ8GroupSize), p0123);
    }

    const int32_t tail_start = full_groups * kQ8GroupSize;
    if (tail_start < dim) {
        quantize_vec_q8_0(x + tail_start, dim - tail_start, out_qs + tail_start, out_scales + full_groups);
    }
}

void gemv_q8_0_naive(float* y, const QuantizedMatrixQ8& W, const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = W.groups_per_row;
    std::vector<int8_t> fallback_qs;
    std::vector<float>  fallback_sc;

    int8_t* x_qs = nullptr;
    float*  x_sc = nullptr;
    if (scratch) {
        x_qs = scratch->alloc_aligned<int8_t>(W.padded_in_dim);
        x_sc = scratch->alloc_aligned<float>(groups_per_row);
    } else {
        fallback_qs.resize(W.padded_in_dim);
        fallback_sc.resize(groups_per_row);
        x_qs = fallback_qs.data();
        x_sc = fallback_sc.data();
    }

    quantize_vec_q8_0(x, W.in_dim, x_qs, x_sc);

    for (int32_t r = 0; r < W.out_dim; ++r) {
        const int8_t* w_q = W.qs.get() + static_cast<std::size_t>(r) * W.padded_in_dim;
        const float*  w_s = W.scales.get() + static_cast<std::size_t>(r) * groups_per_row;
        float sum = 0.0f;
        for (int32_t g = 0; g < groups_per_row; ++g) {
            const int32_t base = g * kQ8GroupSize;
            int32_t isum = 0;
            for (int32_t i = 0; i < kQ8GroupSize; ++i) {
                isum += static_cast<int32_t>(w_q[base + i]) * static_cast<int32_t>(x_qs[base + i]);
            }
            sum += static_cast<float>(isum) * (w_s[g] * x_sc[g]);
        }
        y[r] = sum;
    }
}

void gemv_q8_0_avx2(float* y, const QuantizedMatrixQ8& W, const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = W.groups_per_row;
    std::vector<int8_t> fallback_qs;
    std::vector<float>  fallback_sc;

    int8_t* x_qs = nullptr;
    float*  x_sc = nullptr;
    if (scratch) {
        x_qs = scratch->alloc_aligned<int8_t>(W.padded_in_dim);
        x_sc = scratch->alloc_aligned<float>(groups_per_row);
    } else {
        fallback_qs.resize(W.padded_in_dim);
        fallback_sc.resize(groups_per_row);
        x_qs = fallback_qs.data();
        x_sc = fallback_sc.data();
    }

    quantize_vec_q8_0_avx2(x, W.in_dim, x_qs, x_sc);

    const bool use_omp = (static_cast<int64_t>(W.out_dim) * W.padded_in_dim) >= 32768;
    const __m256i ones16 = _mm256_set1_epi16(1);

#pragma omp parallel for schedule(static) if (use_omp)
    for (int32_t r = 0; r < W.out_dim; ++r) {
        const int8_t* w_q = W.qs.get() + static_cast<std::size_t>(r) * W.padded_in_dim;
        const float*  w_s = W.scales.get() + static_cast<std::size_t>(r) * groups_per_row;
        __m256 acc = _mm256_setzero_ps();

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q + g * kQ8GroupSize));
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + g * kQ8GroupSize));

            // Both w and x are clamped to [-127, 127], so abs(w) fits in [0, 127] and no overflow occurs.
            const __m256i abs_w = _mm256_sign_epi8(vw, vw);
            const __m256i sx    = _mm256_sign_epi8(vx, vw);
            const __m256i p16   = _mm256_maddubs_epi16(abs_w, sx);
            const __m256i p32   = _mm256_madd_epi16(p16, ones16);
            const __m256  fp32  = _mm256_cvtepi32_ps(p32);
            const __m256  vsc   = _mm256_set1_ps(w_s[g] * x_sc[g]);
            acc = _mm256_fmadd_ps(fp32, vsc, acc);
        }
        y[r] = hsum_avx2_q(acc);
    }
}

void gemm_q8_0_avx2(float* C, const float* A, const QuantizedMatrixQ8& W, int32_t M, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = W.groups_per_row;
    const std::size_t a_qs_total = static_cast<std::size_t>(M) * W.padded_in_dim;
    const std::size_t a_sc_total = static_cast<std::size_t>(M) * groups_per_row;

    std::vector<int8_t> fallback_qs;
    std::vector<float>  fallback_sc;
    int8_t* a_qs = nullptr;
    float*  a_sc = nullptr;

    if (scratch) {
        a_qs = scratch->alloc_aligned<int8_t>(a_qs_total);
        a_sc = scratch->alloc_aligned<float>(a_sc_total);
    } else {
        fallback_qs.resize(a_qs_total);
        fallback_sc.resize(a_sc_total);
        a_qs = fallback_qs.data();
        a_sc = fallback_sc.data();
    }

    for (int32_t m = 0; m < M; ++m) {
        quantize_vec_q8_0_avx2(
            A + static_cast<std::size_t>(m) * W.in_dim,
            W.in_dim,
            a_qs + static_cast<std::size_t>(m) * W.padded_in_dim,
            a_sc + static_cast<std::size_t>(m) * groups_per_row);
    }

    const bool use_omp = (static_cast<int64_t>(M) * W.out_dim * W.padded_in_dim) >= 65536;
    const __m256i ones16 = _mm256_set1_epi16(1);

#pragma omp parallel for schedule(static) if (use_omp)
    for (int32_t r = 0; r < W.out_dim; ++r) {
        const int8_t* w_q = W.qs.get() + static_cast<std::size_t>(r) * W.padded_in_dim;
        const float*  w_s = W.scales.get() + static_cast<std::size_t>(r) * groups_per_row;

        for (int32_t m = 0; m < M; ++m) {
            const int8_t* x_q = a_qs + static_cast<std::size_t>(m) * W.padded_in_dim;
            const float*  x_s = a_sc + static_cast<std::size_t>(m) * groups_per_row;
            __m256 acc = _mm256_setzero_ps();
            for (int32_t g = 0; g < groups_per_row; ++g) {
                const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q + g * kQ8GroupSize));
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ8GroupSize));
                const __m256i abs_w = _mm256_sign_epi8(vw, vw);
                const __m256i sx    = _mm256_sign_epi8(vx, vw);
                const __m256i p16   = _mm256_maddubs_epi16(abs_w, sx);
                const __m256i p32   = _mm256_madd_epi16(p16, ones16);
                const __m256  fp32  = _mm256_cvtepi32_ps(p32);
                const __m256  vsc   = _mm256_set1_ps(w_s[g] * x_s[g]);
                acc = _mm256_fmadd_ps(fp32, vsc, acc);
            }
            C[static_cast<std::size_t>(m) * W.out_dim + r] = hsum_avx2_q(acc);
        }
    }
}

} // namespace mini_infer
