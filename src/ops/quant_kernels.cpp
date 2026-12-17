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

inline float q8_dot_1row_avx2(
    const int8_t* w_q,
    const float* w_s,
    const int8_t* x_q,
    const float* x_s,
    int32_t groups_per_row) {
    const __m256i ones16 = _mm256_set1_epi16(1);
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
    return hsum_avx2_q(acc);
}

inline void q8_dot_4rows_avx2(
    float* y_out,
    const int8_t* w_base,
    const float* ws_base,
    const int8_t* x_q,
    const float* x_s,
    int32_t padded_in_dim,
    int32_t groups_per_row,
    const float* bias4 = nullptr) {
    const int8_t* w0 = w_base;
    const int8_t* w1 = w_base + padded_in_dim;
    const int8_t* w2 = w1 + padded_in_dim;
    const int8_t* w3 = w2 + padded_in_dim;

    const float* s0 = ws_base;
    const float* s1 = ws_base + groups_per_row;
    const float* s2 = s1 + groups_per_row;
    const float* s3 = s2 + groups_per_row;

    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int32_t g = 0; g < groups_per_row; ++g) {
        const int32_t off = g * kQ8GroupSize;
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + off));
        const float xs = x_s[g];

        const __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + off));
        const __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + off));
        const __m256i vw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + off));
        const __m256i vw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + off));

        const __m256 fp0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw0, vw0), _mm256_sign_epi8(vx, vw0)), ones16));
        const __m256 fp1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw1, vw1), _mm256_sign_epi8(vx, vw1)), ones16));
        const __m256 fp2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw2, vw2), _mm256_sign_epi8(vx, vw2)), ones16));
        const __m256 fp3 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vw3, vw3), _mm256_sign_epi8(vx, vw3)), ones16));

        acc0 = _mm256_fmadd_ps(fp0, _mm256_set1_ps(s0[g] * xs), acc0);
        acc1 = _mm256_fmadd_ps(fp1, _mm256_set1_ps(s1[g] * xs), acc1);
        acc2 = _mm256_fmadd_ps(fp2, _mm256_set1_ps(s2[g] * xs), acc2);
        acc3 = _mm256_fmadd_ps(fp3, _mm256_set1_ps(s3[g] * xs), acc3);
    }

    const float b0 = bias4 ? bias4[0] : 0.0f;
    const float b1 = bias4 ? bias4[1] : 0.0f;
    const float b2 = bias4 ? bias4[2] : 0.0f;
    const float b3 = bias4 ? bias4[3] : 0.0f;

    y_out[0] = hsum_avx2_q(acc0) + b0;
    y_out[1] = hsum_avx2_q(acc1) + b1;
    y_out[2] = hsum_avx2_q(acc2) + b2;
    y_out[3] = hsum_avx2_q(acc3) + b3;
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

        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i p0123 = _mm256_packs_epi16(p01, p23);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        p0123 = _mm256_permutevar8x32_epi32(p0123, perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_qs + g * kQ8GroupSize), p0123);
    }

    const int32_t tail_start = full_groups * kQ8GroupSize;
    if (tail_start < dim) {
        quantize_vec_q8_0(x + tail_start, dim - tail_start, out_qs + tail_start, out_scales + full_groups);
    }
}

void dequantize_row_q8_0(float* out, const QuantizedMatrixQ8& W, int32_t row) {
    const int8_t* w_q = W.qs_data() + static_cast<std::size_t>(row) * W.padded_in_dim;
    const float*  w_s = W.scales_data() + static_cast<std::size_t>(row) * W.groups_per_row;
    const int32_t full_groups = W.in_dim / kQ8GroupSize;

    for (int32_t g = 0; g < full_groups; ++g) {
        const float sc = w_s[g];
        const __m256 vsc = _mm256_set1_ps(sc);
        const int8_t* gq = w_q + g * kQ8GroupSize;
        float* dst = out + g * kQ8GroupSize;
        for (int32_t sub = 0; sub < 32; sub += 8) {
            const __m128i bytes8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(gq + sub));
            const __m256i ints8  = _mm256_cvtepi8_epi32(bytes8);
            const __m256  fp     = _mm256_mul_ps(_mm256_cvtepi32_ps(ints8), vsc);
            _mm256_storeu_ps(dst + sub, fp);
        }
    }
    for (int32_t c = full_groups * kQ8GroupSize; c < W.in_dim; ++c) {
        const int32_t g = c / kQ8GroupSize;
        out[c] = static_cast<float>(w_q[c]) * w_s[g];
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

    const int8_t* wq_base = W.qs_data();
    const float*  ws_base = W.scales_data();

    for (int32_t r = 0; r < W.out_dim; ++r) {
        const int8_t* w_q = wq_base + static_cast<std::size_t>(r) * W.padded_in_dim;
        const float*  w_s = ws_base + static_cast<std::size_t>(r) * groups_per_row;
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
    const int8_t* wq_base = W.qs_data();
    const float*  ws_base = W.scales_data();

    const int32_t row_blocks = W.out_dim / 4;
#pragma omp parallel for schedule(guided) if (use_omp)
    for (int32_t rb = 0; rb < row_blocks; ++rb) {
        const int32_t r = rb * 4;
        q8_dot_4rows_avx2(
            y + r,
            wq_base + static_cast<std::size_t>(r) * W.padded_in_dim,
            ws_base + static_cast<std::size_t>(r) * groups_per_row,
            x_qs, x_sc, W.padded_in_dim, groups_per_row);
    }

    for (int32_t r = row_blocks * 4; r < W.out_dim; ++r) {
        y[r] = q8_dot_1row_avx2(
            wq_base + static_cast<std::size_t>(r) * W.padded_in_dim,
            ws_base + static_cast<std::size_t>(r) * groups_per_row,
            x_qs, x_sc, groups_per_row);
    }
}

void gemv_q8_0_qkv_avx2(
    float* q, float* k, float* v,
    const QuantizedMatrixQ8& wq, const QuantizedMatrixQ8& wk, const QuantizedMatrixQ8& wv,
    const float* bq, const float* bk, const float* bv,
    const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = wq.groups_per_row;
    std::vector<int8_t> fallback_qs;
    std::vector<float>  fallback_sc;

    int8_t* x_qs = nullptr;
    float*  x_sc = nullptr;
    if (scratch) {
        x_qs = scratch->alloc_aligned<int8_t>(wq.padded_in_dim);
        x_sc = scratch->alloc_aligned<float>(groups_per_row);
    } else {
        fallback_qs.resize(wq.padded_in_dim);
        fallback_sc.resize(groups_per_row);
        x_qs = fallback_qs.data();
        x_sc = fallback_sc.data();
    }

    quantize_vec_q8_0_avx2(x, wq.in_dim, x_qs, x_sc);

    const int32_t total_work = wq.out_dim + wk.out_dim + wv.out_dim;
    const bool use_omp = (static_cast<int64_t>(total_work) * wq.padded_in_dim) >= 32768;

    const int32_t q_blocks = wq.out_dim / 4;
    const int32_t k_blocks = wk.out_dim / 4;
    const int32_t v_blocks = wv.out_dim / 4;

#pragma omp parallel if (use_omp)
    {
#pragma omp for schedule(guided) nowait
        for (int32_t rb = 0; rb < q_blocks; ++rb) {
            const int32_t r = rb * 4;
            q8_dot_4rows_avx2(
                q + r,
                wq.qs_data() + static_cast<std::size_t>(r) * wq.padded_in_dim,
                wq.scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                x_qs, x_sc, wq.padded_in_dim, groups_per_row, bq ? (bq + r) : nullptr);
        }

#pragma omp for schedule(guided) nowait
        for (int32_t rb = 0; rb < k_blocks; ++rb) {
            const int32_t r = rb * 4;
            q8_dot_4rows_avx2(
                k + r,
                wk.qs_data() + static_cast<std::size_t>(r) * wk.padded_in_dim,
                wk.scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                x_qs, x_sc, wk.padded_in_dim, groups_per_row, bk ? (bk + r) : nullptr);
        }

#pragma omp for schedule(guided) nowait
        for (int32_t rb = 0; rb < v_blocks; ++rb) {
            const int32_t r = rb * 4;
            q8_dot_4rows_avx2(
                v + r,
                wv.qs_data() + static_cast<std::size_t>(r) * wv.padded_in_dim,
                wv.scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                x_qs, x_sc, wv.padded_in_dim, groups_per_row, bv ? (bv + r) : nullptr);
        }

#pragma omp single nowait
        {
            for (int32_t r = q_blocks * 4; r < wq.out_dim; ++r) {
                float val = q8_dot_1row_avx2(
                    wq.qs_data() + static_cast<std::size_t>(r) * wq.padded_in_dim,
                    wq.scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                    x_qs, x_sc, groups_per_row);
                q[r] = val + (bq ? bq[r] : 0.0f);
            }
            for (int32_t r = k_blocks * 4; r < wk.out_dim; ++r) {
                float val = q8_dot_1row_avx2(
                    wk.qs_data() + static_cast<std::size_t>(r) * wk.padded_in_dim,
                    wk.scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                    x_qs, x_sc, groups_per_row);
                k[r] = val + (bk ? bk[r] : 0.0f);
            }
            for (int32_t r = v_blocks * 4; r < wv.out_dim; ++r) {
                float val = q8_dot_1row_avx2(
                    wv.qs_data() + static_cast<std::size_t>(r) * wv.padded_in_dim,
                    wv.scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                    x_qs, x_sc, groups_per_row);
                v[r] = val + (bv ? bv[r] : 0.0f);
            }
        }
    }
}

void gemv_q8_0_gate_up_swiglu_avx2(
    float* out,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    const float* x,
    ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = w_gate.groups_per_row;
    std::vector<int8_t> fallback_qs;
    std::vector<float>  fallback_sc;

    int8_t* x_qs = nullptr;
    float*  x_sc = nullptr;
    if (scratch) {
        x_qs = scratch->alloc_aligned<int8_t>(w_gate.padded_in_dim);
        x_sc = scratch->alloc_aligned<float>(groups_per_row);
    } else {
        fallback_qs.resize(w_gate.padded_in_dim);
        fallback_sc.resize(groups_per_row);
        x_qs = fallback_qs.data();
        x_sc = fallback_sc.data();
    }

    quantize_vec_q8_0_avx2(x, w_gate.in_dim, x_qs, x_sc);

    const int32_t hidden_dim = w_gate.out_dim;
    const bool use_omp = (static_cast<int64_t>(hidden_dim) * w_gate.padded_in_dim) >= 16384;
    const int8_t* wg_q = w_gate.qs_data();
    const float*  wg_s = w_gate.scales_data();
    const int8_t* wu_q = w_up.qs_data();
    const float*  wu_s = w_up.scales_data();
    const __m256i ones16 = _mm256_set1_epi16(1);

    const int32_t row_blocks = hidden_dim / 2;
#pragma omp parallel for schedule(guided) if (use_omp)
    for (int32_t rb = 0; rb < row_blocks; ++rb) {
        const int32_t r = rb * 2;
        const int8_t* g0 = wg_q + static_cast<std::size_t>(r) * w_gate.padded_in_dim;
        const int8_t* g1 = g0 + w_gate.padded_in_dim;
        const float* gs0 = wg_s + static_cast<std::size_t>(r) * groups_per_row;
        const float* gs1 = gs0 + groups_per_row;

        const int8_t* u0 = wu_q + static_cast<std::size_t>(r) * w_up.padded_in_dim;
        const int8_t* u1 = u0 + w_up.padded_in_dim;
        const float* us0 = wu_s + static_cast<std::size_t>(r) * groups_per_row;
        const float* us1 = us0 + groups_per_row;

        __m256 ag0 = _mm256_setzero_ps();
        __m256 ag1 = _mm256_setzero_ps();
        __m256 au0 = _mm256_setzero_ps();
        __m256 au1 = _mm256_setzero_ps();

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const int32_t off = g * kQ8GroupSize;
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + off));
            const float xs = x_sc[g];

            const __m256i vwg0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0 + off));
            const __m256i vwg1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g1 + off));
            const __m256i vwu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + off));
            const __m256i vwu1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + off));

            const __m256 fg0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vwg0, vwg0), _mm256_sign_epi8(vx, vwg0)), ones16));
            const __m256 fg1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vwg1, vwg1), _mm256_sign_epi8(vx, vwg1)), ones16));
            const __m256 fu0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vwu0, vwu0), _mm256_sign_epi8(vx, vwu0)), ones16));
            const __m256 fu1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vwu1, vwu1), _mm256_sign_epi8(vx, vwu1)), ones16));

            ag0 = _mm256_fmadd_ps(fg0, _mm256_set1_ps(gs0[g] * xs), ag0);
            ag1 = _mm256_fmadd_ps(fg1, _mm256_set1_ps(gs1[g] * xs), ag1);
            au0 = _mm256_fmadd_ps(fu0, _mm256_set1_ps(us0[g] * xs), au0);
            au1 = _mm256_fmadd_ps(fu1, _mm256_set1_ps(us1[g] * xs), au1);
        }

        const float gate0 = hsum_avx2_q(ag0);
        const float gate1 = hsum_avx2_q(ag1);
        const float up0   = hsum_avx2_q(au0);
        const float up1   = hsum_avx2_q(au1);
        out[r]     = (gate0 / (1.0f + std::exp(-gate0))) * up0;
        out[r + 1] = (gate1 / (1.0f + std::exp(-gate1))) * up1;
    }

    if ((hidden_dim & 1) != 0) {
        const int32_t r = hidden_dim - 1;
        const float gate = q8_dot_1row_avx2(
            wg_q + static_cast<std::size_t>(r) * w_gate.padded_in_dim,
            wg_s + static_cast<std::size_t>(r) * groups_per_row,
            x_qs, x_sc, groups_per_row);
        const float up = q8_dot_1row_avx2(
            wu_q + static_cast<std::size_t>(r) * w_up.padded_in_dim,
            wu_s + static_cast<std::size_t>(r) * groups_per_row,
            x_qs, x_sc, groups_per_row);
        out[r] = (gate / (1.0f + std::exp(-gate))) * up;
    }
}

namespace {

template <int kRows>
inline void q8_gemm_tile(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& W,
    int32_t m0,
    int32_t n0,
    int32_t n1) {
    const int32_t N = W.out_dim;
    const int32_t groups_per_row = W.groups_per_row;
    const int8_t* wq_base = W.qs_data();
    const float*  ws_base = W.scales_data();
    const __m256i ones16 = _mm256_set1_epi16(1);

    const int8_t* xq[kRows];
    const float*  xs[kRows];
    float*        cp[kRows];
    for (int i = 0; i < kRows; ++i) {
        xq[i] = a_qs + static_cast<std::size_t>(m0 + i) * W.padded_in_dim;
        xs[i] = a_sc + static_cast<std::size_t>(m0 + i) * groups_per_row;
        cp[i] = C    + static_cast<std::size_t>(m0 + i) * N;
    }

    for (int32_t r = n0; r < n1; ++r) {
        const int8_t* w_q = wq_base + static_cast<std::size_t>(r) * W.padded_in_dim;
        const float*  w_s = ws_base + static_cast<std::size_t>(r) * groups_per_row;

        __m256 acc[kRows];
        for (int i = 0; i < kRows; ++i) {
            acc[i] = _mm256_setzero_ps();
        }

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const int32_t off = g * kQ8GroupSize;
            const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q + off));
            const __m256i abs_w = _mm256_sign_epi8(vw, vw);
            const float ws = w_s[g];

            for (int i = 0; i < kRows; ++i) {
                const __m256i vxi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i] + off));
                const __m256 fi = _mm256_cvtepi32_ps(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(vxi, vw)), ones16));
                acc[i] = _mm256_fmadd_ps(fi, _mm256_set1_ps(ws * xs[i][g]), acc[i]);
            }
        }

        for (int i = 0; i < kRows; ++i) {
            cp[i][r] = hsum_avx2_q(acc[i]);
        }
    }
}

template <int kRows>
inline void q8_gate_up_swiglu_tile(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    int32_t m0,
    int32_t n0,
    int32_t n1) {
    const int32_t N = w_gate.out_dim;
    const int32_t groups_per_row = w_gate.groups_per_row;
    const int8_t* wg_q = w_gate.qs_data();
    const float*  wg_s = w_gate.scales_data();
    const int8_t* wu_q = w_up.qs_data();
    const float*  wu_s = w_up.scales_data();
    const __m256i ones16 = _mm256_set1_epi16(1);

    const int8_t* xq[kRows];
    const float*  xs[kRows];
    float*        out[kRows];
    for (int i = 0; i < kRows; ++i) {
        xq[i]  = a_qs + static_cast<std::size_t>(m0 + i) * w_gate.padded_in_dim;
        xs[i]  = a_sc + static_cast<std::size_t>(m0 + i) * groups_per_row;
        out[i] = HB   + static_cast<std::size_t>(m0 + i) * N;
    }

    for (int32_t r = n0; r < n1; ++r) {
        const int8_t* g_q = wg_q + static_cast<std::size_t>(r) * w_gate.padded_in_dim;
        const float*  g_s = wg_s + static_cast<std::size_t>(r) * groups_per_row;
        const int8_t* u_q = wu_q + static_cast<std::size_t>(r) * w_up.padded_in_dim;
        const float*  u_s = wu_s + static_cast<std::size_t>(r) * groups_per_row;

        __m256 ag[kRows];
        __m256 au[kRows];
        for (int i = 0; i < kRows; ++i) {
            ag[i] = _mm256_setzero_ps();
            au[i] = _mm256_setzero_ps();
        }

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const int32_t off = g * kQ8GroupSize;
            const __m256i vwg = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_q + off));
            const __m256i abs_wg = _mm256_sign_epi8(vwg, vwg);
            const float gs = g_s[g];

            const __m256i vwu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q + off));
            const __m256i abs_wu = _mm256_sign_epi8(vwu, vwu);
            const float us = u_s[g];

            for (int i = 0; i < kRows; ++i) {
                const __m256i vxi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i] + off));
                const float x_scale = xs[i][g];
                const __m256 fg = _mm256_cvtepi32_ps(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(abs_wg, _mm256_sign_epi8(vxi, vwg)), ones16));
                const __m256 fu = _mm256_cvtepi32_ps(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(abs_wu, _mm256_sign_epi8(vxi, vwu)), ones16));
                ag[i] = _mm256_fmadd_ps(fg, _mm256_set1_ps(gs * x_scale), ag[i]);
                au[i] = _mm256_fmadd_ps(fu, _mm256_set1_ps(us * x_scale), au[i]);
            }
        }

        for (int i = 0; i < kRows; ++i) {
            const float gate_val = hsum_avx2_q(ag[i]);
            const float up_val   = hsum_avx2_q(au[i]);
            out[i][r] = (gate_val / (1.0f + std::exp(-gate_val))) * up_val;
        }
    }
}

inline void dispatch_q8_gemm_tile(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& W,
    int32_t m0,
    int32_t m_cnt,
    int32_t n0,
    int32_t n1) {
    switch (m_cnt) {
        case 4: q8_gemm_tile<4>(C, a_qs, a_sc, W, m0, n0, n1); break;
        case 3: q8_gemm_tile<3>(C, a_qs, a_sc, W, m0, n0, n1); break;
        case 2: q8_gemm_tile<2>(C, a_qs, a_sc, W, m0, n0, n1); break;
        case 1: q8_gemm_tile<1>(C, a_qs, a_sc, W, m0, n0, n1); break;
        default: break;
    }
}

inline void dispatch_q8_gate_up_swiglu_tile(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    int32_t m0,
    int32_t m_cnt,
    int32_t n0,
    int32_t n1) {
    switch (m_cnt) {
        case 4: q8_gate_up_swiglu_tile<4>(HB, a_qs, a_sc, w_gate, w_up, m0, n0, n1); break;
        case 3: q8_gate_up_swiglu_tile<3>(HB, a_qs, a_sc, w_gate, w_up, m0, n0, n1); break;
        case 2: q8_gate_up_swiglu_tile<2>(HB, a_qs, a_sc, w_gate, w_up, m0, n0, n1); break;
        case 1: q8_gate_up_swiglu_tile<1>(HB, a_qs, a_sc, w_gate, w_up, m0, n0, n1); break;
        default: break;
    }
}

} // namespace

void quantize_rows_q8_0_avx2(
    const float* A,
    int32_t M,
    int32_t K,
    int32_t padded_k,
    int8_t* out_qs,
    float* out_sc) {
    const int32_t groups_per_row = padded_k / kQ8GroupSize;
#pragma omp parallel for schedule(static) if (M >= 16)
    for (int32_t m = 0; m < M; ++m) {
        quantize_vec_q8_0_avx2(
            A + static_cast<std::size_t>(m) * K,
            K,
            out_qs + static_cast<std::size_t>(m) * padded_k,
            out_sc + static_cast<std::size_t>(m) * groups_per_row);
    }
}

void gemm_q8_0_prequant_avx2(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& W,
    int32_t M) {
    const int32_t N = W.out_dim;
    // nb-outer L1-reuse tiling: keep W[n0..n1] in L1 across all mb blocks to stream weights once from DRAM.
    constexpr int32_t kTileN = 16;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t n_blocks = (N + kTileN - 1) / kTileN;
    const bool use_omp = (static_cast<int64_t>(M) * N * W.padded_in_dim) >= 32768;

    if (n_blocks < 16 && m_blocks >= 4) {
        const int32_t total_tiles = m_blocks * n_blocks;
        const int32_t omp_chunk = std::max<int32_t>(1, total_tiles / 64);
#pragma omp parallel for schedule(dynamic, omp_chunk) if (use_omp)
        for (int32_t tile = 0; tile < total_tiles; ++tile) {
            const int32_t nb = tile / m_blocks;
            const int32_t mb = tile % m_blocks;
            const int32_t m0 = mb * 4;
            const int32_t n0 = nb * kTileN;
            const int32_t n1 = std::min(N, n0 + kTileN);
            dispatch_q8_gemm_tile(C, a_qs, a_sc, W, m0, std::min(4, M - m0), n0, n1);
        }
        return;
    }

    const int32_t omp_chunk = std::max<int32_t>(1, n_blocks / 64);
#pragma omp parallel for schedule(dynamic, omp_chunk) if (use_omp)
    for (int32_t nb = 0; nb < n_blocks; ++nb) {
        const int32_t n0 = nb * kTileN;
        const int32_t n1 = std::min(N, n0 + kTileN);
        for (int32_t mb = 0; mb < m_blocks; ++mb) {
            const int32_t m0 = mb * 4;
            dispatch_q8_gemm_tile(C, a_qs, a_sc, W, m0, std::min(4, M - m0), n0, n1);
        }
    }
}

void gemm_q8_0_qkv_prequant_avx2(
    float* Q,
    float* K,
    float* V,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& wq,
    const QuantizedMatrixQ8& wk,
    const QuantizedMatrixQ8& wv,
    int32_t M) {
    constexpr int32_t kTileN = 16;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t nq_blocks = (wq.out_dim + kTileN - 1) / kTileN;
    const int32_t nk_blocks = (wk.out_dim + kTileN - 1) / kTileN;
    const int32_t nv_blocks = (wv.out_dim + kTileN - 1) / kTileN;
    const int32_t total_n_blocks = nq_blocks + nk_blocks + nv_blocks;
    const int64_t total_ops = static_cast<int64_t>(M) *
        (wq.out_dim + wk.out_dim + wv.out_dim) * wq.padded_in_dim;
    const bool use_omp = total_ops >= 32768;
    const int32_t omp_chunk = std::max<int32_t>(1, total_n_blocks / 64);

#pragma omp parallel for schedule(dynamic, omp_chunk) if (use_omp)
    for (int32_t nb = 0; nb < total_n_blocks; ++nb) {
        float* C = nullptr;
        const QuantizedMatrixQ8* W = nullptr;
        int32_t local_nb = nb;
        if (nb < nq_blocks) {
            C = Q;
            W = &wq;
        } else if (nb < nq_blocks + nk_blocks) {
            C = K;
            W = &wk;
            local_nb = nb - nq_blocks;
        } else {
            C = V;
            W = &wv;
            local_nb = nb - nq_blocks - nk_blocks;
        }
        const int32_t n0 = local_nb * kTileN;
        const int32_t n1 = std::min(W->out_dim, n0 + kTileN);
        for (int32_t mb = 0; mb < m_blocks; ++mb) {
            const int32_t m0 = mb * 4;
            dispatch_q8_gemm_tile(C, a_qs, a_sc, *W, m0, std::min(4, M - m0), n0, n1);
        }
    }
}

void gemm_q8_0_gate_up_swiglu_prequant_avx2(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    int32_t M) {
    constexpr int32_t kTileN = 16;
    const int32_t N = w_gate.out_dim;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t n_blocks = (N + kTileN - 1) / kTileN;
    const bool use_omp = (static_cast<int64_t>(M) * N * w_gate.padded_in_dim) >= 16384;
    const int32_t omp_chunk = std::max<int32_t>(1, n_blocks / 64);

#pragma omp parallel for schedule(dynamic, omp_chunk) if (use_omp)
    for (int32_t nb = 0; nb < n_blocks; ++nb) {
        const int32_t n0 = nb * kTileN;
        const int32_t n1 = std::min(N, n0 + kTileN);
        for (int32_t mb = 0; mb < m_blocks; ++mb) {
            const int32_t m0 = mb * 4;
            dispatch_q8_gate_up_swiglu_tile(
                HB, a_qs, a_sc, w_gate, w_up, m0, std::min(4, M - m0), n0, n1);
        }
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

    quantize_rows_q8_0_avx2(A, M, W.in_dim, W.padded_in_dim, a_qs, a_sc);
    gemm_q8_0_prequant_avx2(C, a_qs, a_sc, W, M);
}

} // namespace mini_infer
