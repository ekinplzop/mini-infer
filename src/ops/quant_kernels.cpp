#include "mini_infer/kernels.h"
#include "mini_infer/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#define MINI_HAS_TARGET_AVXVNNI 1
#define MINI_TARGET_AVXVNNI __attribute__((target("avx2,fma,avxvnni")))
#else
#define MINI_HAS_TARGET_AVXVNNI 0
#define MINI_TARGET_AVXVNNI
#endif

namespace mini_infer {

namespace {

constexpr int kF16RoundQ = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

inline uint16_t fp32_to_fp16_q(float x) noexcept {
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(x), kF16RoundQ), 0));
}

inline float fp16_to_fp32_q(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

inline uint64_t xgetbv_0() noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}

bool detect_avx_vnni_runtime() noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    const bool has_osxsave = ((ecx & (1u << 27)) != 0);
    const bool has_avx     = ((ecx & (1u << 28)) != 0);
    if (!has_osxsave || !has_avx) {
        return false;
    }
    // Confirm OS saves/restores YMM registers (XCR0 bits 1 & 2)
    if ((xgetbv_0() & 0x6ull) != 0x6ull) {
        return false;
    }
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    const bool has_avx2 = ((ebx & (1u << 5)) != 0);
    if (!has_avx2) {
        return false;
    }
    if (!__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    // CPUID(EAX=7, ECX=1).EAX bit 4 = AVX-VNNI
    return (eax & (1u << 4)) != 0;
#else
    return false;
#endif
}

std::atomic<int> g_vnni_supported{-1};
std::atomic<int> g_vnni_enabled{-1};

inline float hsum_avx2_q(__m256 v) noexcept {
    __m128 low  = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    low = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(low);
    __m128 sums = _mm_add_ps(low, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int8_t clamp_i8_127(float val) noexcept {
    int32_t iv = static_cast<int32_t>(std::lround(val));
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return static_cast<int8_t>(iv);
}

inline uint8_t clamp_u4_15(float val) noexcept {
    int32_t iv = static_cast<int32_t>(std::lround(val));
    if (iv > 15) iv = 15;
    if (iv < 0) iv = 0;
    return static_cast<uint8_t>(iv);
}

inline __m256i unpack_q4_32_u8(const uint8_t* packed16) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed16));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(p, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask);
    return _mm256_set_m128i(hi, lo);
}

inline float q8_dot_1row_avx2(
    const int8_t* w_q,
    const float* w_s,
    const int8_t* x_q,
    const float* x_s,
    int32_t groups_per_row) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int32_t g = 0; g < groups_per_row; ++g) {
        const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q + g * kQ8GroupSize));
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ8GroupSize));
        const __m256i abs_w = _mm256_sign_epi8(vw, vw);
        const __m256i sx    = _mm256_sign_epi8(vx, vw);
        const __m256i p16   = _mm256_maddubs_epi16(abs_w, sx);
        const __m256i p32   = _mm256_madd_epi16(p16, ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(w_s[g] * x_s[g]), acc);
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
    const float* bias4 = nullptr) noexcept {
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

    y_out[0] = hsum_avx2_q(acc0) + (bias4 ? bias4[0] : 0.0f);
    y_out[1] = hsum_avx2_q(acc1) + (bias4 ? bias4[1] : 0.0f);
    y_out[2] = hsum_avx2_q(acc2) + (bias4 ? bias4[2] : 0.0f);
    y_out[3] = hsum_avx2_q(acc3) + (bias4 ? bias4[3] : 0.0f);
}

#if MINI_HAS_TARGET_AVXVNNI

MINI_TARGET_AVXVNNI inline float hsum_vnni(__m256 v) noexcept {
    __m128 low  = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    low = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(low);
    __m128 sums = _mm_add_ps(low, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

MINI_TARGET_AVXVNNI inline int32_t hsum_i32_vnni(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

MINI_TARGET_AVXVNNI inline __m256i sub_lane0_i32(__m256i v, int32_t delta) noexcept {
    return _mm256_sub_epi32(v, _mm256_castsi128_si256(_mm_cvtsi32_si128(delta)));
}

MINI_TARGET_AVXVNNI inline __m256i unpack_q4_32_u8_vnni(const uint8_t* packed16) noexcept {
    const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed16));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(p, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask);
    return _mm256_set_m128i(hi, lo);
}

MINI_TARGET_AVXVNNI inline int32_t q8_group_dot_vnni_impl(
    const int8_t* w,
    int16_t x_sum,
    const int8_t* x) noexcept {
    const __m256i bias80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i vuw = _mm256_xor_si256(vw, bias80); // w + 128 in [1, 255]
    const __m256i p32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), vuw, vx);
    return hsum_i32_vnni(p32) - (static_cast<int32_t>(x_sum) << 7);
}

MINI_TARGET_AVXVNNI inline float q8_dot_1row_vnni(
    const int8_t* w_q,
    const float* w_s,
    const int8_t* x_q,
    const float* x_s,
    const int16_t* x_sum,
    int32_t groups_per_row) noexcept {
    const __m256i bias80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();
    for (int32_t g = 0; g < groups_per_row; ++g) {
        const __m256i vuw = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q + g * kQ8GroupSize)), bias80);
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ8GroupSize));
        const __m256i p32 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, vuw, vx), static_cast<int32_t>(x_sum[g]) << 7);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(w_s[g] * x_s[g]), acc);
    }
    return hsum_vnni(acc);
}

MINI_TARGET_AVXVNNI inline void q8_dot_4rows_vnni(
    float* y_out,
    const int8_t* w_base,
    const float* ws_base,
    const int8_t* x_q,
    const float* x_s,
    const int16_t* x_sum,
    int32_t padded_in_dim,
    int32_t groups_per_row,
    const float* bias4 = nullptr) noexcept {
    const int8_t* w0 = w_base;
    const int8_t* w1 = w_base + padded_in_dim;
    const int8_t* w2 = w1 + padded_in_dim;
    const int8_t* w3 = w2 + padded_in_dim;

    const float* s0 = ws_base;
    const float* s1 = ws_base + groups_per_row;
    const float* s2 = s1 + groups_per_row;
    const float* s3 = s2 + groups_per_row;

    const __m256i bias80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int32_t g = 0; g < groups_per_row; ++g) {
        const int32_t off = g * kQ8GroupSize;
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + off));
        const int32_t corr = static_cast<int32_t>(x_sum[g]) << 7;
        const float xs = x_s[g];

        const __m256i uw0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + off)), bias80);
        const __m256i uw1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + off)), bias80);
        const __m256i uw2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + off)), bias80);
        const __m256i uw3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + off)), bias80);

        const __m256i p0 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, uw0, vx), corr);
        const __m256i p1 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, uw1, vx), corr);
        const __m256i p2 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, uw2, vx), corr);
        const __m256i p3 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, uw3, vx), corr);

        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0[g] * xs), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1[g] * xs), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(s2[g] * xs), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(s3[g] * xs), acc3);
    }

    y_out[0] = hsum_vnni(acc0) + (bias4 ? bias4[0] : 0.0f);
    y_out[1] = hsum_vnni(acc1) + (bias4 ? bias4[1] : 0.0f);
    y_out[2] = hsum_vnni(acc2) + (bias4 ? bias4[2] : 0.0f);
    y_out[3] = hsum_vnni(acc3) + (bias4 ? bias4[3] : 0.0f);
}

MINI_TARGET_AVXVNNI inline void q8_gate_up_swiglu_2rows_vnni(
    float* out_r,
    const int8_t* wg_q,
    const float* wg_s,
    const int8_t* wu_q,
    const float* wu_s,
    const int8_t* x_qs,
    const float* x_sc,
    const int16_t* x_sum,
    int32_t r,
    int32_t padded_in_dim,
    int32_t groups_per_row) noexcept {
    const int8_t* g0 = wg_q + static_cast<std::size_t>(r) * padded_in_dim;
    const int8_t* g1 = g0 + padded_in_dim;
    const float* gs0 = wg_s + static_cast<std::size_t>(r) * groups_per_row;
    const float* gs1 = gs0 + groups_per_row;

    const int8_t* u0 = wu_q + static_cast<std::size_t>(r) * padded_in_dim;
    const int8_t* u1 = u0 + padded_in_dim;
    const float* us0 = wu_s + static_cast<std::size_t>(r) * groups_per_row;
    const float* us1 = us0 + groups_per_row;

    const __m256i bias80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i zero = _mm256_setzero_si256();
    __m256 ag0 = _mm256_setzero_ps();
    __m256 ag1 = _mm256_setzero_ps();
    __m256 au0 = _mm256_setzero_ps();
    __m256 au1 = _mm256_setzero_ps();

    for (int32_t g = 0; g < groups_per_row; ++g) {
        const int32_t off = g * kQ8GroupSize;
        const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + off));
        const int32_t corr = static_cast<int32_t>(x_sum[g]) << 7;
        const float xs = x_sc[g];

        const __m256i ug0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0 + off)), bias80);
        const __m256i ug1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g1 + off)), bias80);
        const __m256i uu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + off)), bias80);
        const __m256i uu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + off)), bias80);

        const __m256i pg0 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, ug0, vx), corr);
        const __m256i pg1 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, ug1, vx), corr);
        const __m256i pu0 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, uu0, vx), corr);
        const __m256i pu1 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, uu1, vx), corr);

        ag0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg0), _mm256_set1_ps(gs0[g] * xs), ag0);
        ag1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg1), _mm256_set1_ps(gs1[g] * xs), ag1);
        au0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu0), _mm256_set1_ps(us0[g] * xs), au0);
        au1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu1), _mm256_set1_ps(us1[g] * xs), au1);
    }

    const float gate0 = hsum_vnni(ag0);
    const float gate1 = hsum_vnni(ag1);
    const float up0   = hsum_vnni(au0);
    const float up1   = hsum_vnni(au1);
    out_r[0] = (gate0 / (1.0f + std::exp(-gate0))) * up0;
    out_r[1] = (gate1 / (1.0f + std::exp(-gate1))) * up1;
}

template <int kRows>
MINI_TARGET_AVXVNNI inline void q8_gemm_tile_vnni(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ8& W,
    int32_t m0,
    int32_t n0,
    int32_t n1) noexcept {
    const int32_t N = W.out_dim;
    const int32_t groups_per_row = W.groups_per_row;
    const int8_t* wq_base = W.qs_data();
    const float*  ws_base = W.scales_data();
    const __m256i bias80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i zero = _mm256_setzero_si256();

    const int8_t*  xq[kRows];
    const float*   xs[kRows];
    const int16_t* xu[kRows];
    float*         cp[kRows];
    for (int i = 0; i < kRows; ++i) {
        xq[i] = a_qs   + static_cast<std::size_t>(m0 + i) * W.padded_in_dim;
        xs[i] = a_sc   + static_cast<std::size_t>(m0 + i) * groups_per_row;
        xu[i] = a_sums + static_cast<std::size_t>(m0 + i) * groups_per_row;
        cp[i] = C      + static_cast<std::size_t>(m0 + i) * N;
    }

    for (int32_t r = n0; r < n1; ++r) {
        const int8_t* w_q = wq_base + static_cast<std::size_t>(r) * W.padded_in_dim;
        const float*  w_s = ws_base + static_cast<std::size_t>(r) * groups_per_row;

        __m256 acc[kRows];
        for (int i = 0; i < kRows; ++i) acc[i] = _mm256_setzero_ps();

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const int32_t off = g * kQ8GroupSize;
            const __m256i vuw = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q + off)), bias80);
            const float ws = w_s[g];

            for (int i = 0; i < kRows; ++i) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i] + off));
                const __m256i p32 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, vuw, vx), static_cast<int32_t>(xu[i][g]) << 7);
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ws * xs[i][g]), acc[i]);
            }
        }

        for (int i = 0; i < kRows; ++i) cp[i][r] = hsum_vnni(acc[i]);
    }
}

template <int kRows>
MINI_TARGET_AVXVNNI inline void q8_gate_up_swiglu_tile_vnni(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    int32_t m0,
    int32_t n0,
    int32_t n1) noexcept {
    const int32_t N = w_gate.out_dim;
    const int32_t groups_per_row = w_gate.groups_per_row;
    const int8_t* wg_q = w_gate.qs_data();
    const float*  wg_s = w_gate.scales_data();
    const int8_t* wu_q = w_up.qs_data();
    const float*  wu_s = w_up.scales_data();
    const __m256i bias80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i zero = _mm256_setzero_si256();

    const int8_t*  xq[kRows];
    const float*   xs[kRows];
    const int16_t* xu[kRows];
    float*         out[kRows];
    for (int i = 0; i < kRows; ++i) {
        xq[i]  = a_qs   + static_cast<std::size_t>(m0 + i) * w_gate.padded_in_dim;
        xs[i]  = a_sc   + static_cast<std::size_t>(m0 + i) * groups_per_row;
        xu[i]  = a_sums + static_cast<std::size_t>(m0 + i) * groups_per_row;
        out[i] = HB     + static_cast<std::size_t>(m0 + i) * N;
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
            const __m256i vuwg = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_q + off)), bias80);
            const __m256i vuwu = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q + off)), bias80);
            const float gs = g_s[g];
            const float us = u_s[g];

            for (int i = 0; i < kRows; ++i) {
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i] + off));
                const int32_t corr = static_cast<int32_t>(xu[i][g]) << 7;
                const float x_scale = xs[i][g];
                const __m256i pg = sub_lane0_i32(_mm256_dpbusd_epi32(zero, vuwg, vx), corr);
                const __m256i pu = sub_lane0_i32(_mm256_dpbusd_epi32(zero, vuwu, vx), corr);
                ag[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_set1_ps(gs * x_scale), ag[i]);
                au[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu), _mm256_set1_ps(us * x_scale), au[i]);
            }
        }

        for (int i = 0; i < kRows; ++i) {
            const float gv = hsum_vnni(ag[i]);
            const float uv = hsum_vnni(au[i]);
            out[i][r] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
    }
}

// ---------- Q4_0 W4A8 AVX-VNNI inner kernels ----------

MINI_TARGET_AVXVNNI inline float q4_dot_1row_vnni(
    const uint8_t* w_q,
    const uint16_t* w_s,
    const int8_t* x_q,
    const float* x_s,
    const int16_t* x_sum,
    int32_t groups_per_row) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc = _mm256_setzero_ps();
    for (int32_t g = 0; g < groups_per_row; ++g) {
        const __m256i qw = unpack_q4_32_u8_vnni(w_q + g * 16);
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ4GroupSize));
        const __m256i p32 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, qw, qx), static_cast<int32_t>(x_sum[g]) << 3);
        const float ws = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(w_s[g]))));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ws * x_s[g]), acc);
    }
    return hsum_vnni(acc);
}

MINI_TARGET_AVXVNNI inline void q4_dot_4rows_vnni(
    float* y_out,
    const uint8_t* w_base,
    const uint16_t* ws_base,
    const int8_t* x_q,
    const float* x_s,
    const int16_t* x_sum,
    int32_t row_qs_bytes,
    int32_t groups_per_row,
    const float* bias4 = nullptr) noexcept {
    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w0 + row_qs_bytes;
    const uint8_t* w2 = w1 + row_qs_bytes;
    const uint8_t* w3 = w2 + row_qs_bytes;

    const uint16_t* s0 = ws_base;
    const uint16_t* s1 = s0 + groups_per_row;
    const uint16_t* s2 = s1 + groups_per_row;
    const uint16_t* s3 = s2 + groups_per_row;

    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int32_t g = 0; g < groups_per_row; ++g) {
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ4GroupSize));
        const int32_t corr = static_cast<int32_t>(x_sum[g]) << 3;
        const float xs = x_s[g];

        const __m256i p0 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, unpack_q4_32_u8_vnni(w0 + g * 16), qx), corr);
        const __m256i p1 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, unpack_q4_32_u8_vnni(w1 + g * 16), qx), corr);
        const __m256i p2 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, unpack_q4_32_u8_vnni(w2 + g * 16), qx), corr);
        const __m256i p3 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, unpack_q4_32_u8_vnni(w3 + g * 16), qx), corr);

        const float fs0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(s0[g])))) * xs;
        const float fs1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(s1[g])))) * xs;
        const float fs2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(s2[g])))) * xs;
        const float fs3 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(s3[g])))) * xs;

        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(fs0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(fs1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(fs2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(fs3), acc3);
    }

    y_out[0] = hsum_vnni(acc0) + (bias4 ? bias4[0] : 0.0f);
    y_out[1] = hsum_vnni(acc1) + (bias4 ? bias4[1] : 0.0f);
    y_out[2] = hsum_vnni(acc2) + (bias4 ? bias4[2] : 0.0f);
    y_out[3] = hsum_vnni(acc3) + (bias4 ? bias4[3] : 0.0f);
}

MINI_TARGET_AVXVNNI inline void q4_gate_up_swiglu_2rows_vnni(
    float* out_r,
    const uint8_t* wg_q,
    const uint16_t* wg_s,
    const uint8_t* wu_q,
    const uint16_t* wu_s,
    const int8_t* x_q,
    const float* x_s,
    const int16_t* x_sum,
    int32_t r,
    int32_t row_qs_bytes,
    int32_t groups_per_row) noexcept {
    const uint8_t* g0 = wg_q + static_cast<std::size_t>(r) * row_qs_bytes;
    const uint8_t* g1 = g0 + row_qs_bytes;
    const uint16_t* gs0 = wg_s + static_cast<std::size_t>(r) * groups_per_row;
    const uint16_t* gs1 = gs0 + groups_per_row;
    const uint8_t* u0 = wu_q + static_cast<std::size_t>(r) * row_qs_bytes;
    const uint8_t* u1 = u0 + row_qs_bytes;
    const uint16_t* us0 = wu_s + static_cast<std::size_t>(r) * groups_per_row;
    const uint16_t* us1 = us0 + groups_per_row;

    const __m256i zero = _mm256_setzero_si256();
    __m256 ag0 = _mm256_setzero_ps();
    __m256 ag1 = _mm256_setzero_ps();
    __m256 au0 = _mm256_setzero_ps();
    __m256 au1 = _mm256_setzero_ps();

    for (int32_t g = 0; g < groups_per_row; ++g) {
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ4GroupSize));
        const int32_t corr = static_cast<int32_t>(x_sum[g]) << 3;
        const float xs = x_s[g];

        const __m256i pg0 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, unpack_q4_32_u8_vnni(g0 + g * 16), qx), corr);
        const __m256i pg1 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, unpack_q4_32_u8_vnni(g1 + g * 16), qx), corr);
        const __m256i pu0 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, unpack_q4_32_u8_vnni(u0 + g * 16), qx), corr);
        const __m256i pu1 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, unpack_q4_32_u8_vnni(u1 + g * 16), qx), corr);

        ag0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg0), _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(gs0[g]))) * xs), ag0);
        ag1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg1), _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(gs1[g]))) * xs), ag1);
        au0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu0), _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(us0[g]))) * xs), au0);
        au1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu1), _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(us1[g]))) * xs), au1);
    }

    const float gate0 = hsum_vnni(ag0);
    const float gate1 = hsum_vnni(ag1);
    const float up0   = hsum_vnni(au0);
    const float up1   = hsum_vnni(au1);
    out_r[0] = (gate0 / (1.0f + std::exp(-gate0))) * up0;
    out_r[1] = (gate1 / (1.0f + std::exp(-gate1))) * up1;
}

template <int kRows>
MINI_TARGET_AVXVNNI inline void q4_gemm_tile_vnni(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ4& W,
    int32_t m0,
    int32_t n0,
    int32_t n1) noexcept {
    const int32_t N = W.out_dim;
    const int32_t groups_per_row = W.groups_per_row;
    const std::size_t row_qb = W.row_qs_bytes();
    const uint8_t*  wq_base = W.qs_data();
    const uint16_t* ws_base = W.scales_data();
    const __m256i zero = _mm256_setzero_si256();

    const int8_t*  xq[kRows];
    const float*   xs[kRows];
    const int16_t* xu[kRows];
    float*         cp[kRows];
    for (int i = 0; i < kRows; ++i) {
        xq[i] = a_qs   + static_cast<std::size_t>(m0 + i) * W.padded_in_dim;
        xs[i] = a_sc   + static_cast<std::size_t>(m0 + i) * groups_per_row;
        xu[i] = a_sums + static_cast<std::size_t>(m0 + i) * groups_per_row;
        cp[i] = C      + static_cast<std::size_t>(m0 + i) * N;
    }

    for (int32_t r = n0; r < n1; ++r) {
        const uint8_t*  w_q = wq_base + static_cast<std::size_t>(r) * row_qb;
        const uint16_t* w_s = ws_base + static_cast<std::size_t>(r) * groups_per_row;

        __m256 acc[kRows];
        for (int i = 0; i < kRows; ++i) acc[i] = _mm256_setzero_ps();

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const __m256i qw = unpack_q4_32_u8_vnni(w_q + g * 16);
            const float ws = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(w_s[g]))));
            const int32_t off = g * kQ4GroupSize;
            for (int i = 0; i < kRows; ++i) {
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i] + off));
                const __m256i p32 = sub_lane0_i32(_mm256_dpbusd_epi32(zero, qw, qx), static_cast<int32_t>(xu[i][g]) << 3);
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ws * xs[i][g]), acc[i]);
            }
        }
        for (int i = 0; i < kRows; ++i) cp[i][r] = hsum_vnni(acc[i]);
    }
}

template <int kRows>
MINI_TARGET_AVXVNNI inline void q4_gate_up_swiglu_tile_vnni(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ4& w_gate,
    const QuantizedMatrixQ4& w_up,
    int32_t m0,
    int32_t n0,
    int32_t n1) noexcept {
    const int32_t N = w_gate.out_dim;
    const int32_t groups_per_row = w_gate.groups_per_row;
    const std::size_t row_qb = w_gate.row_qs_bytes();
    const uint8_t*  wg_q = w_gate.qs_data();
    const uint16_t* wg_s = w_gate.scales_data();
    const uint8_t*  wu_q = w_up.qs_data();
    const uint16_t* wu_s = w_up.scales_data();
    const __m256i zero = _mm256_setzero_si256();

    const int8_t*  xq[kRows];
    const float*   xs[kRows];
    const int16_t* xu[kRows];
    float*         out[kRows];
    for (int i = 0; i < kRows; ++i) {
        xq[i]  = a_qs   + static_cast<std::size_t>(m0 + i) * w_gate.padded_in_dim;
        xs[i]  = a_sc   + static_cast<std::size_t>(m0 + i) * groups_per_row;
        xu[i]  = a_sums + static_cast<std::size_t>(m0 + i) * groups_per_row;
        out[i] = HB     + static_cast<std::size_t>(m0 + i) * N;
    }

    for (int32_t r = n0; r < n1; ++r) {
        const uint8_t*  g_q = wg_q + static_cast<std::size_t>(r) * row_qb;
        const uint16_t* g_s = wg_s + static_cast<std::size_t>(r) * groups_per_row;
        const uint8_t*  u_q = wu_q + static_cast<std::size_t>(r) * row_qb;
        const uint16_t* u_s = wu_s + static_cast<std::size_t>(r) * groups_per_row;

        __m256 ag[kRows];
        __m256 au[kRows];
        for (int i = 0; i < kRows; ++i) {
            ag[i] = _mm256_setzero_ps();
            au[i] = _mm256_setzero_ps();
        }

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const __m256i qwg = unpack_q4_32_u8_vnni(g_q + g * 16);
            const __m256i qwu = unpack_q4_32_u8_vnni(u_q + g * 16);
            const float gs = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(g_s[g]))));
            const float us = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(u_s[g]))));
            const int32_t off = g * kQ4GroupSize;
            for (int i = 0; i < kRows; ++i) {
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i] + off));
                const int32_t corr = static_cast<int32_t>(xu[i][g]) << 3;
                const float x_scale = xs[i][g];
                const __m256i pg = sub_lane0_i32(_mm256_dpbusd_epi32(zero, qwg, qx), corr);
                const __m256i pu = sub_lane0_i32(_mm256_dpbusd_epi32(zero, qwu, qx), corr);
                ag[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_set1_ps(gs * x_scale), ag[i]);
                au[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu), _mm256_set1_ps(us * x_scale), au[i]);
            }
        }
        for (int i = 0; i < kRows; ++i) {
            const float gv = hsum_vnni(ag[i]);
            const float uv = hsum_vnni(au[i]);
            out[i][r] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
    }
}

#endif // MINI_HAS_TARGET_AVXVNNI

// ---------- Q4_0 W4A8 AVX2 inner kernels ----------

inline float q4_dot_1row_avx2(
    const uint8_t* w_q,
    const uint16_t* w_s,
    const int8_t* x_q,
    const float* x_s,
    const int16_t* x_sum,
    int32_t groups_per_row) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int32_t g = 0; g < groups_per_row; ++g) {
        const __m256i qw = unpack_q4_32_u8(w_q + g * 16);
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ4GroupSize));
        const __m256i p32 = _mm256_sub_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16),
            _mm256_castsi128_si256(_mm_cvtsi32_si128(static_cast<int32_t>(x_sum[g]) << 3)));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_fp32_q(w_s[g]) * x_s[g]), acc);
    }
    return hsum_avx2_q(acc);
}

inline void q4_dot_4rows_avx2(
    float* y_out,
    const uint8_t* w_base,
    const uint16_t* ws_base,
    const int8_t* x_q,
    const float* x_s,
    const int16_t* x_sum,
    int32_t row_qs_bytes,
    int32_t groups_per_row,
    const float* bias4 = nullptr) noexcept {
    const uint8_t* w0 = w_base;
    const uint8_t* w1 = w0 + row_qs_bytes;
    const uint8_t* w2 = w1 + row_qs_bytes;
    const uint8_t* w3 = w2 + row_qs_bytes;

    const uint16_t* s0 = ws_base;
    const uint16_t* s1 = s0 + groups_per_row;
    const uint16_t* s2 = s1 + groups_per_row;
    const uint16_t* s3 = s2 + groups_per_row;

    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int32_t g = 0; g < groups_per_row; ++g) {
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ4GroupSize));
        const __m256i corr = _mm256_castsi128_si256(_mm_cvtsi32_si128(static_cast<int32_t>(x_sum[g]) << 3));
        const float xs = x_s[g];

        const __m256i p0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_32_u8(w0 + g * 16), qx), ones16), corr);
        const __m256i p1 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_32_u8(w1 + g * 16), qx), ones16), corr);
        const __m256i p2 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_32_u8(w2 + g * 16), qx), ones16), corr);
        const __m256i p3 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_32_u8(w3 + g * 16), qx), ones16), corr);

        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(fp16_to_fp32_q(s0[g]) * xs), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(fp16_to_fp32_q(s1[g]) * xs), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_set1_ps(fp16_to_fp32_q(s2[g]) * xs), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_set1_ps(fp16_to_fp32_q(s3[g]) * xs), acc3);
    }

    y_out[0] = hsum_avx2_q(acc0) + (bias4 ? bias4[0] : 0.0f);
    y_out[1] = hsum_avx2_q(acc1) + (bias4 ? bias4[1] : 0.0f);
    y_out[2] = hsum_avx2_q(acc2) + (bias4 ? bias4[2] : 0.0f);
    y_out[3] = hsum_avx2_q(acc3) + (bias4 ? bias4[3] : 0.0f);
}

inline void q4_gate_up_swiglu_2rows_avx2(
    float* out_r,
    const uint8_t* wg_q,
    const uint16_t* wg_s,
    const uint8_t* wu_q,
    const uint16_t* wu_s,
    const int8_t* x_q,
    const float* x_s,
    const int16_t* x_sum,
    int32_t r,
    int32_t row_qs_bytes,
    int32_t groups_per_row) noexcept {
    const uint8_t* g0 = wg_q + static_cast<std::size_t>(r) * row_qs_bytes;
    const uint8_t* g1 = g0 + row_qs_bytes;
    const uint16_t* gs0 = wg_s + static_cast<std::size_t>(r) * groups_per_row;
    const uint16_t* gs1 = gs0 + groups_per_row;
    const uint8_t* u0 = wu_q + static_cast<std::size_t>(r) * row_qs_bytes;
    const uint8_t* u1 = u0 + row_qs_bytes;
    const uint16_t* us0 = wu_s + static_cast<std::size_t>(r) * groups_per_row;
    const uint16_t* us1 = us0 + groups_per_row;

    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 ag0 = _mm256_setzero_ps();
    __m256 ag1 = _mm256_setzero_ps();
    __m256 au0 = _mm256_setzero_ps();
    __m256 au1 = _mm256_setzero_ps();

    for (int32_t g = 0; g < groups_per_row; ++g) {
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_q + g * kQ4GroupSize));
        const __m256i corr = _mm256_castsi128_si256(_mm_cvtsi32_si128(static_cast<int32_t>(x_sum[g]) << 3));
        const float xs = x_s[g];

        const __m256i pg0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_32_u8(g0 + g * 16), qx), ones16), corr);
        const __m256i pg1 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_32_u8(g1 + g * 16), qx), ones16), corr);
        const __m256i pu0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_32_u8(u0 + g * 16), qx), ones16), corr);
        const __m256i pu1 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_q4_32_u8(u1 + g * 16), qx), ones16), corr);

        ag0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg0), _mm256_set1_ps(fp16_to_fp32_q(gs0[g]) * xs), ag0);
        ag1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg1), _mm256_set1_ps(fp16_to_fp32_q(gs1[g]) * xs), ag1);
        au0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu0), _mm256_set1_ps(fp16_to_fp32_q(us0[g]) * xs), au0);
        au1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu1), _mm256_set1_ps(fp16_to_fp32_q(us1[g]) * xs), au1);
    }

    const float gate0 = hsum_avx2_q(ag0);
    const float gate1 = hsum_avx2_q(ag1);
    const float up0   = hsum_avx2_q(au0);
    const float up1   = hsum_avx2_q(au1);
    out_r[0] = (gate0 / (1.0f + std::exp(-gate0))) * up0;
    out_r[1] = (gate1 / (1.0f + std::exp(-gate1))) * up1;
}

template <int kRows>
inline void q8_gemm_tile(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& W,
    int32_t m0,
    int32_t n0,
    int32_t n1) noexcept {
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
        for (int i = 0; i < kRows; ++i) acc[i] = _mm256_setzero_ps();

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

        for (int i = 0; i < kRows; ++i) cp[i][r] = hsum_avx2_q(acc[i]);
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
    int32_t n1) noexcept {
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

template <int kRows>
inline void q4_gemm_tile_avx2(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ4& W,
    int32_t m0,
    int32_t n0,
    int32_t n1) noexcept {
    const int32_t N = W.out_dim;
    const int32_t groups_per_row = W.groups_per_row;
    const std::size_t row_qb = W.row_qs_bytes();
    const uint8_t*  wq_base = W.qs_data();
    const uint16_t* ws_base = W.scales_data();
    const __m256i ones16 = _mm256_set1_epi16(1);

    const int8_t*  xq[kRows];
    const float*   xs[kRows];
    const int16_t* xu[kRows];
    float*         cp[kRows];
    for (int i = 0; i < kRows; ++i) {
        xq[i] = a_qs   + static_cast<std::size_t>(m0 + i) * W.padded_in_dim;
        xs[i] = a_sc   + static_cast<std::size_t>(m0 + i) * groups_per_row;
        xu[i] = a_sums + static_cast<std::size_t>(m0 + i) * groups_per_row;
        cp[i] = C      + static_cast<std::size_t>(m0 + i) * N;
    }

    for (int32_t r = n0; r < n1; ++r) {
        const uint8_t*  w_q = wq_base + static_cast<std::size_t>(r) * row_qb;
        const uint16_t* w_s = ws_base + static_cast<std::size_t>(r) * groups_per_row;

        __m256 acc[kRows];
        for (int i = 0; i < kRows; ++i) acc[i] = _mm256_setzero_ps();

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const __m256i qw = unpack_q4_32_u8(w_q + g * 16);
            const float ws = fp16_to_fp32_q(w_s[g]);
            const int32_t off = g * kQ4GroupSize;
            for (int i = 0; i < kRows; ++i) {
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i] + off));
                const __m256i corr = _mm256_castsi128_si256(_mm_cvtsi32_si128(static_cast<int32_t>(xu[i][g]) << 3));
                const __m256i p32 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qw, qx), ones16), corr);
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(ws * xs[i][g]), acc[i]);
            }
        }
        for (int i = 0; i < kRows; ++i) cp[i][r] = hsum_avx2_q(acc[i]);
    }
}

template <int kRows>
inline void q4_gate_up_swiglu_tile_avx2(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ4& w_gate,
    const QuantizedMatrixQ4& w_up,
    int32_t m0,
    int32_t n0,
    int32_t n1) noexcept {
    const int32_t N = w_gate.out_dim;
    const int32_t groups_per_row = w_gate.groups_per_row;
    const std::size_t row_qb = w_gate.row_qs_bytes();
    const uint8_t*  wg_q = w_gate.qs_data();
    const uint16_t* wg_s = w_gate.scales_data();
    const uint8_t*  wu_q = w_up.qs_data();
    const uint16_t* wu_s = w_up.scales_data();
    const __m256i ones16 = _mm256_set1_epi16(1);

    const int8_t*  xq[kRows];
    const float*   xs[kRows];
    const int16_t* xu[kRows];
    float*         out[kRows];
    for (int i = 0; i < kRows; ++i) {
        xq[i]  = a_qs   + static_cast<std::size_t>(m0 + i) * w_gate.padded_in_dim;
        xs[i]  = a_sc   + static_cast<std::size_t>(m0 + i) * groups_per_row;
        xu[i]  = a_sums + static_cast<std::size_t>(m0 + i) * groups_per_row;
        out[i] = HB     + static_cast<std::size_t>(m0 + i) * N;
    }

    for (int32_t r = n0; r < n1; ++r) {
        const uint8_t*  g_q = wg_q + static_cast<std::size_t>(r) * row_qb;
        const uint16_t* g_s = wg_s + static_cast<std::size_t>(r) * groups_per_row;
        const uint8_t*  u_q = wu_q + static_cast<std::size_t>(r) * row_qb;
        const uint16_t* u_s = wu_s + static_cast<std::size_t>(r) * groups_per_row;

        __m256 ag[kRows];
        __m256 au[kRows];
        for (int i = 0; i < kRows; ++i) {
            ag[i] = _mm256_setzero_ps();
            au[i] = _mm256_setzero_ps();
        }

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const __m256i qwg = unpack_q4_32_u8(g_q + g * 16);
            const __m256i qwu = unpack_q4_32_u8(u_q + g * 16);
            const float gs = fp16_to_fp32_q(g_s[g]);
            const float us = fp16_to_fp32_q(u_s[g]);
            const int32_t off = g * kQ4GroupSize;
            for (int i = 0; i < kRows; ++i) {
                const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[i] + off));
                const __m256i corr = _mm256_castsi128_si256(_mm_cvtsi32_si128(static_cast<int32_t>(xu[i][g]) << 3));
                const float x_scale = xs[i][g];
                const __m256i pg = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qwg, qx), ones16), corr);
                const __m256i pu = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(qwu, qx), ones16), corr);
                ag[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pg), _mm256_set1_ps(gs * x_scale), ag[i]);
                au[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pu), _mm256_set1_ps(us * x_scale), au[i]);
            }
        }
        for (int i = 0; i < kRows; ++i) {
            const float gv = hsum_avx2_q(ag[i]);
            const float uv = hsum_avx2_q(au[i]);
            out[i][r] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
    }
}

inline void dispatch_q8_gemm_tile(
    float* C, const int8_t* a_qs, const float* a_sc, const int16_t* a_sums, const QuantizedMatrixQ8& W,
    int32_t m0, int32_t m_cnt, int32_t n0, int32_t n1, bool use_vnni) noexcept {
#if MINI_HAS_TARGET_AVXVNNI
    if (use_vnni && a_sums) {
        switch (m_cnt) {
            case 4: q8_gemm_tile_vnni<4>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
            case 3: q8_gemm_tile_vnni<3>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
            case 2: q8_gemm_tile_vnni<2>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
            case 1: q8_gemm_tile_vnni<1>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
            default: break;
        }
        return;
    }
#else
    (void)use_vnni;
    (void)a_sums;
#endif
    switch (m_cnt) {
        case 4: q8_gemm_tile<4>(C, a_qs, a_sc, W, m0, n0, n1); break;
        case 3: q8_gemm_tile<3>(C, a_qs, a_sc, W, m0, n0, n1); break;
        case 2: q8_gemm_tile<2>(C, a_qs, a_sc, W, m0, n0, n1); break;
        case 1: q8_gemm_tile<1>(C, a_qs, a_sc, W, m0, n0, n1); break;
        default: break;
    }
}

inline void dispatch_q8_gate_up_swiglu_tile(
    float* HB, const int8_t* a_qs, const float* a_sc, const int16_t* a_sums,
    const QuantizedMatrixQ8& w_gate, const QuantizedMatrixQ8& w_up,
    int32_t m0, int32_t m_cnt, int32_t n0, int32_t n1, bool use_vnni) noexcept {
#if MINI_HAS_TARGET_AVXVNNI
    if (use_vnni && a_sums) {
        switch (m_cnt) {
            case 4: q8_gate_up_swiglu_tile_vnni<4>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
            case 3: q8_gate_up_swiglu_tile_vnni<3>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
            case 2: q8_gate_up_swiglu_tile_vnni<2>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
            case 1: q8_gate_up_swiglu_tile_vnni<1>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
            default: break;
        }
        return;
    }
#else
    (void)use_vnni;
    (void)a_sums;
#endif
    switch (m_cnt) {
        case 4: q8_gate_up_swiglu_tile<4>(HB, a_qs, a_sc, w_gate, w_up, m0, n0, n1); break;
        case 3: q8_gate_up_swiglu_tile<3>(HB, a_qs, a_sc, w_gate, w_up, m0, n0, n1); break;
        case 2: q8_gate_up_swiglu_tile<2>(HB, a_qs, a_sc, w_gate, w_up, m0, n0, n1); break;
        case 1: q8_gate_up_swiglu_tile<1>(HB, a_qs, a_sc, w_gate, w_up, m0, n0, n1); break;
        default: break;
    }
}

inline void dispatch_q4_gemm_tile(
    float* C, const int8_t* a_qs, const float* a_sc, const int16_t* a_sums,
    const QuantizedMatrixQ4& W, int32_t m0, int32_t m_cnt, int32_t n0, int32_t n1, bool use_vnni) noexcept {
#if MINI_HAS_TARGET_AVXVNNI
    if (use_vnni) {
        switch (m_cnt) {
            case 4: q4_gemm_tile_vnni<4>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
            case 3: q4_gemm_tile_vnni<3>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
            case 2: q4_gemm_tile_vnni<2>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
            case 1: q4_gemm_tile_vnni<1>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
            default: break;
        }
        return;
    }
#else
    (void)use_vnni;
#endif
    switch (m_cnt) {
        case 4: q4_gemm_tile_avx2<4>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
        case 3: q4_gemm_tile_avx2<3>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
        case 2: q4_gemm_tile_avx2<2>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
        case 1: q4_gemm_tile_avx2<1>(C, a_qs, a_sc, a_sums, W, m0, n0, n1); break;
        default: break;
    }
}

inline void dispatch_q4_gate_up_swiglu_tile(
    float* HB, const int8_t* a_qs, const float* a_sc, const int16_t* a_sums,
    const QuantizedMatrixQ4& w_gate, const QuantizedMatrixQ4& w_up,
    int32_t m0, int32_t m_cnt, int32_t n0, int32_t n1, bool use_vnni) noexcept {
#if MINI_HAS_TARGET_AVXVNNI
    if (use_vnni) {
        switch (m_cnt) {
            case 4: q4_gate_up_swiglu_tile_vnni<4>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
            case 3: q4_gate_up_swiglu_tile_vnni<3>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
            case 2: q4_gate_up_swiglu_tile_vnni<2>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
            case 1: q4_gate_up_swiglu_tile_vnni<1>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
            default: break;
        }
        return;
    }
#else
    (void)use_vnni;
#endif
    switch (m_cnt) {
        case 4: q4_gate_up_swiglu_tile_avx2<4>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
        case 3: q4_gate_up_swiglu_tile_avx2<3>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
        case 2: q4_gate_up_swiglu_tile_avx2<2>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
        case 1: q4_gate_up_swiglu_tile_avx2<1>(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, n0, n1); break;
        default: break;
    }
}

} // namespace

// ---------------- Public Runtime CPUID Controls ----------------

bool cpu_supports_avx_vnni() noexcept {
    int cached = g_vnni_supported.load(std::memory_order_acquire);
    if (cached < 0) {
        cached = detect_avx_vnni_runtime() ? 1 : 0;
        g_vnni_supported.store(cached, std::memory_order_release);
    }
    return cached != 0;
}

bool is_avx_vnni_enabled() noexcept {
    int en = g_vnni_enabled.load(std::memory_order_acquire);
    if (en < 0) {
        en = cpu_supports_avx_vnni() ? 1 : 0;
        g_vnni_enabled.store(en, std::memory_order_release);
    }
    return en != 0 && cpu_supports_avx_vnni();
}

void set_avx_vnni_enabled(bool enabled) noexcept {
    g_vnni_enabled.store((enabled && cpu_supports_avx_vnni()) ? 1 : 0, std::memory_order_release);
}

int32_t q8_group_dot_avx2(const int8_t* w, const int8_t* x) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(vx, vw));
    return hsum_epi32_avx2(_mm256_madd_epi16(p16, ones16));
}

int32_t q8_group_dot_vnni(const int8_t* w, int16_t x_sum, const int8_t* x) noexcept {
#if MINI_HAS_TARGET_AVXVNNI
    if (cpu_supports_avx_vnni()) {
        return q8_group_dot_vnni_impl(w, x_sum, x);
    }
#else
    (void)x_sum;
#endif
    return q8_group_dot_avx2(w, x);
}

// ---------------- QuantizedMatrixQ8 Quantizers ----------------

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
        int8_t*  dst_q   = qm.qs.get() + static_cast<std::size_t>(r) * qm.padded_in_dim;
        float*   dst_s   = qm.scales.get() + static_cast<std::size_t>(r) * qm.groups_per_row;

        for (int32_t g = 0; g < qm.groups_per_row; ++g) {
            const int32_t c_start = g * kQ8GroupSize;
            const int32_t c_end   = std::min(c_start + kQ8GroupSize, in_dim);

            float max_abs = 0.0f;
            for (int32_t c = c_start; c < c_end; ++c) {
                const float av = std::fabs(src[c]);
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

QuantizedMatrixQ4 quantize_fp32_to_q4_0(const float* W, int32_t out_dim, int32_t in_dim, QuantStats* stats) {
    QuantizedMatrixQ4 qm;
    qm.out_dim        = out_dim;
    qm.in_dim         = in_dim;
    qm.padded_in_dim  = ((in_dim + kQ4GroupSize - 1) / kQ4GroupSize) * kQ4GroupSize;
    qm.groups_per_row = qm.padded_in_dim / kQ4GroupSize;

    const std::size_t row_qb   = qm.row_qs_bytes();
    const std::size_t total_qs = static_cast<std::size_t>(out_dim) * row_qb;
    const std::size_t total_sc = static_cast<std::size_t>(out_dim) * qm.groups_per_row;
    qm.qs     = make_aligned_array<uint8_t>(total_qs);
    qm.scales = make_aligned_array<uint16_t>(total_sc);
    std::memset(qm.qs.get(), 0x88, total_qs); // zero-point 8 for padded tail

    double sq_err = 0.0;
    double dot_orig_deq = 0.0;
    double norm_orig = 0.0;
    double norm_deq  = 0.0;

    for (int32_t r = 0; r < out_dim; ++r) {
        const float* src  = W + static_cast<std::size_t>(r) * in_dim;
        uint8_t*  dst_q   = qm.qs.get() + static_cast<std::size_t>(r) * row_qb;
        uint16_t* dst_s   = qm.scales.get() + static_cast<std::size_t>(r) * qm.groups_per_row;

        for (int32_t g = 0; g < qm.groups_per_row; ++g) {
            const int32_t c_start = g * kQ4GroupSize;
            const int32_t c_end   = std::min(c_start + kQ4GroupSize, in_dim);

            float max_val = 0.0f;
            float min_val = 0.0f;
            for (int32_t c = c_start; c < c_end; ++c) {
                if (src[c] > max_val) max_val = src[c];
                if (src[c] < min_val) min_val = src[c];
            }
            const float scale_f32 = std::max(max_val / 7.0f, -min_val / 8.0f);
            const uint16_t scale_f16 = fp32_to_fp16_q(scale_f32);
            const float d = fp16_to_fp32_q(scale_f16);
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst_s[g] = scale_f16;

            uint8_t qbuf[32];
            for (int i = 0; i < 32; ++i) qbuf[i] = 8;
            for (int32_t c = c_start; c < c_end; ++c) {
                const uint8_t qv = clamp_u4_15(src[c] * inv_d + 8.0f);
                qbuf[c - c_start] = qv;
                if (stats) {
                    const float deq = static_cast<float>(static_cast<int32_t>(qv) - 8) * d;
                    const double orig = static_cast<double>(src[c]);
                    const double diff = orig - static_cast<double>(deq);
                    sq_err += diff * diff;
                    dot_orig_deq += orig * static_cast<double>(deq);
                    norm_orig += orig * orig;
                    norm_deq  += static_cast<double>(deq) * static_cast<double>(deq);
                }
            }
            uint8_t* gp = dst_q + g * 16;
            for (int j = 0; j < 16; ++j) {
                gp[j] = static_cast<uint8_t>((qbuf[j] & 0x0Fu) | ((qbuf[j + 16] & 0x0Fu) << 4));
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

        for (int32_t i = start; i < end; ++i) out_qs[i] = clamp_i8_127(x[i] * inv_scale);
        for (int32_t i = end; i < start + kQ8GroupSize; ++i) out_qs[i] = 0;
    }
}

void quantize_vec_q8_0_avx2(const float* x, int32_t dim, int8_t* out_qs, float* out_scales) {
    const int32_t full_groups = dim / kQ8GroupSize;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i vmax = _mm256_set1_epi32(127);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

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
        __m256i i0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(v0, v_inv))));
        __m256i i1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(v1, v_inv))));
        __m256i i2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(v2, v_inv))));
        __m256i i3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(v3, v_inv))));

        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i p0123 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_qs + g * kQ8GroupSize), p0123);
    }

    const int32_t tail_start = full_groups * kQ8GroupSize;
    if (tail_start < dim) {
        quantize_vec_q8_0(x + tail_start, dim - tail_start, out_qs + tail_start, out_scales + full_groups);
    }
}

void quantize_vec_q8_0_with_sums_avx2(
    const float* x,
    int32_t dim,
    int8_t* out_qs,
    float* out_scales,
    int16_t* out_sums) {
    const int32_t full_groups = dim / kQ8GroupSize;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i vmax = _mm256_set1_epi32(127);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i bias80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i zero = _mm256_setzero_si256();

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
        __m256i i0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(v0, v_inv))));
        __m256i i1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(v1, v_inv))));
        __m256i i2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(v2, v_inv))));
        __m256i i3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmax, _mm256_cvtps_epi32(_mm256_mul_ps(v3, v_inv))));

        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i p0123 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_qs + g * kQ8GroupSize), p0123);

        const __m256i sad = _mm256_sad_epu8(_mm256_xor_si256(p0123, bias80), zero);
        const int32_t usum =
            static_cast<int32_t>(_mm256_extract_epi64(sad, 0)) +
            static_cast<int32_t>(_mm256_extract_epi64(sad, 1)) +
            static_cast<int32_t>(_mm256_extract_epi64(sad, 2)) +
            static_cast<int32_t>(_mm256_extract_epi64(sad, 3));
        out_sums[g] = static_cast<int16_t>(usum - 4096);
    }

    const int32_t tail_start = full_groups * kQ8GroupSize;
    if (tail_start < dim) {
        quantize_vec_q8_0(x + tail_start, dim - tail_start, out_qs + tail_start, out_scales + full_groups);
        int32_t gsum = 0;
        for (int32_t i = 0; i < kQ8GroupSize; ++i) gsum += static_cast<int32_t>(out_qs[tail_start + i]);
        out_sums[full_groups] = static_cast<int16_t>(gsum);
    }
}

void dequantize_row_q8_0(float* out, const QuantizedMatrixQ8& W, int32_t row) {
    const int8_t* w_q = W.qs_data() + static_cast<std::size_t>(row) * W.padded_in_dim;
    const float*  w_s = W.scales_data() + static_cast<std::size_t>(row) * W.groups_per_row;
    const int32_t full_groups = W.in_dim / kQ8GroupSize;

    for (int32_t g = 0; g < full_groups; ++g) {
        const __m256 vsc = _mm256_set1_ps(w_s[g]);
        const int8_t* gq = w_q + g * kQ8GroupSize;
        float* dst = out + g * kQ8GroupSize;
        for (int32_t sub = 0; sub < 32; sub += 8) {
            const __m128i bytes8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(gq + sub));
            const __m256  fp     = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes8)), vsc);
            _mm256_storeu_ps(dst + sub, fp);
        }
    }
    for (int32_t c = full_groups * kQ8GroupSize; c < W.in_dim; ++c) {
        out[c] = static_cast<float>(w_q[c]) * w_s[c / kQ8GroupSize];
    }
}

void dequantize_row_q4_0(float* out, const QuantizedMatrixQ4& W, int32_t row) {
    const uint8_t*  w_q = W.qs_data() + static_cast<std::size_t>(row) * W.row_qs_bytes();
    const uint16_t* w_s = W.scales_data() + static_cast<std::size_t>(row) * W.groups_per_row;
    const int32_t full_groups = W.in_dim / kQ4GroupSize;
    const __m256i eight = _mm256_set1_epi32(8);

    for (int32_t g = 0; g < full_groups; ++g) {
        const __m256 vsc = _mm256_set1_ps(fp16_to_fp32_q(w_s[g]));
        const __m256i qw = unpack_q4_32_u8(w_q + g * 16);
        const __m128i lo16 = _mm256_castsi256_si128(qw);
        const __m128i hi16 = _mm256_extracti128_si256(qw, 1);
        float* dst = out + g * kQ4GroupSize;
        _mm256_storeu_ps(dst,      _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo16), eight)), vsc));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8)), eight)), vsc));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi16), eight)), vsc));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8)), eight)), vsc));
    }
    for (int32_t c = full_groups * kQ4GroupSize; c < W.in_dim; ++c) {
        const int32_t g = c / kQ4GroupSize;
        const int32_t j = c % kQ4GroupSize;
        const uint8_t byte = w_q[g * 16 + (j & 15)];
        const int32_t qv = (j < 16) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
        out[c] = static_cast<float>(qv - 8) * fp16_to_fp32_q(w_s[g]);
    }
}

// ---------------- Q8_0 GEMV / Fused / GEMM ----------------

void gemv_q8_0_naive(float* y, const QuantizedMatrixQ8& W, const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = W.groups_per_row;
    std::vector<int8_t> fallback_qs;
    std::vector<float>  fallback_sc;
    int8_t* x_qs = scratch ? scratch->alloc_aligned<int8_t>(W.padded_in_dim) : (fallback_qs.resize(W.padded_in_dim), fallback_qs.data());
    float*  x_sc = scratch ? scratch->alloc_aligned<float>(groups_per_row)   : (fallback_sc.resize(groups_per_row), fallback_sc.data());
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
    const bool use_vnni = is_avx_vnni_enabled();
    std::vector<int8_t>  fallback_qs;
    std::vector<float>   fallback_sc;
    std::vector<int16_t> fallback_sum;
    int8_t*  x_qs  = scratch ? scratch->alloc_aligned<int8_t>(W.padded_in_dim) : (fallback_qs.resize(W.padded_in_dim), fallback_qs.data());
    float*   x_sc  = scratch ? scratch->alloc_aligned<float>(groups_per_row)   : (fallback_sc.resize(groups_per_row), fallback_sc.data());
    int16_t* x_sum = nullptr;
    if (use_vnni) {
        x_sum = scratch ? scratch->alloc_aligned<int16_t>(groups_per_row) : (fallback_sum.resize(groups_per_row), fallback_sum.data());
        quantize_vec_q8_0_with_sums_avx2(x, W.in_dim, x_qs, x_sc, x_sum);
    } else {
        quantize_vec_q8_0_avx2(x, W.in_dim, x_qs, x_sc);
    }

    const bool use_par = (static_cast<int64_t>(W.out_dim) * W.padded_in_dim) >= 32768;
    const int8_t* wq_base = W.qs_data();
    const float*  ws_base = W.scales_data();
    const int32_t row_blocks = W.out_dim / 4;

    auto run_rb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t rb = b; rb < e; ++rb) {
            const int32_t r = rb * 4;
#if MINI_HAS_TARGET_AVXVNNI
            if (use_vnni) {
                q8_dot_4rows_vnni(
                    y + r,
                    wq_base + static_cast<std::size_t>(r) * W.padded_in_dim,
                    ws_base + static_cast<std::size_t>(r) * groups_per_row,
                    x_qs, x_sc, x_sum, W.padded_in_dim, groups_per_row);
                continue;
            }
#endif
            q8_dot_4rows_avx2(
                y + r,
                wq_base + static_cast<std::size_t>(r) * W.padded_in_dim,
                ws_base + static_cast<std::size_t>(r) * groups_per_row,
                x_qs, x_sc, W.padded_in_dim, groups_per_row);
        }
    };
    if (use_par && row_blocks > 0) {
        const int32_t grain = std::max<int32_t>(4, row_blocks / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, row_blocks, grain, run_rb);
    } else {
        run_rb(0, row_blocks, 0);
    }

    for (int32_t r = row_blocks * 4; r < W.out_dim; ++r) {
#if MINI_HAS_TARGET_AVXVNNI
        if (use_vnni) {
            y[r] = q8_dot_1row_vnni(
                wq_base + static_cast<std::size_t>(r) * W.padded_in_dim,
                ws_base + static_cast<std::size_t>(r) * groups_per_row,
                x_qs, x_sc, x_sum, groups_per_row);
            continue;
        }
#endif
        y[r] = q8_dot_1row_avx2(
            wq_base + static_cast<std::size_t>(r) * W.padded_in_dim,
            ws_base + static_cast<std::size_t>(r) * groups_per_row,
            x_qs, x_sc, groups_per_row);
    }
    (void)x_sum;
    (void)use_vnni;
}

void gemv_q8_0_qkv_avx2(
    float* q, float* k, float* v,
    const QuantizedMatrixQ8& wq, const QuantizedMatrixQ8& wk, const QuantizedMatrixQ8& wv,
    const float* bq, const float* bk, const float* bv,
    const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = wq.groups_per_row;
    const bool use_vnni = is_avx_vnni_enabled();
    std::vector<int8_t>  fallback_qs;
    std::vector<float>   fallback_sc;
    std::vector<int16_t> fallback_sum;
    int8_t*  x_qs  = scratch ? scratch->alloc_aligned<int8_t>(wq.padded_in_dim) : (fallback_qs.resize(wq.padded_in_dim), fallback_qs.data());
    float*   x_sc  = scratch ? scratch->alloc_aligned<float>(groups_per_row)    : (fallback_sc.resize(groups_per_row), fallback_sc.data());
    int16_t* x_sum = nullptr;
    if (use_vnni) {
        x_sum = scratch ? scratch->alloc_aligned<int16_t>(groups_per_row) : (fallback_sum.resize(groups_per_row), fallback_sum.data());
        quantize_vec_q8_0_with_sums_avx2(x, wq.in_dim, x_qs, x_sc, x_sum);
    } else {
        quantize_vec_q8_0_avx2(x, wq.in_dim, x_qs, x_sc);
    }

    const int32_t q_blocks = wq.out_dim / 4;
    const int32_t k_blocks = wk.out_dim / 4;
    const int32_t v_blocks = wv.out_dim / 4;
    const int32_t total_blocks = q_blocks + k_blocks + v_blocks;
    const bool use_par = (static_cast<int64_t>(wq.out_dim + wk.out_dim + wv.out_dim) * wq.padded_in_dim) >= 32768;

    auto run_qkv = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t idx = b; idx < e; ++idx) {
            float* dst = nullptr;
            const QuantizedMatrixQ8* W = nullptr;
            const float* bias = nullptr;
            int32_t r = 0;
            if (idx < q_blocks) {
                r = idx * 4; dst = q + r; W = &wq; bias = bq ? (bq + r) : nullptr;
            } else if (idx < q_blocks + k_blocks) {
                r = (idx - q_blocks) * 4; dst = k + r; W = &wk; bias = bk ? (bk + r) : nullptr;
            } else {
                r = (idx - q_blocks - k_blocks) * 4; dst = v + r; W = &wv; bias = bv ? (bv + r) : nullptr;
            }
#if MINI_HAS_TARGET_AVXVNNI
            if (use_vnni) {
                q8_dot_4rows_vnni(
                    dst,
                    W->qs_data() + static_cast<std::size_t>(r) * W->padded_in_dim,
                    W->scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                    x_qs, x_sc, x_sum, W->padded_in_dim, groups_per_row, bias);
                continue;
            }
#endif
            q8_dot_4rows_avx2(
                dst,
                W->qs_data() + static_cast<std::size_t>(r) * W->padded_in_dim,
                W->scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                x_qs, x_sc, W->padded_in_dim, groups_per_row, bias);
        }
    };
    if (use_par && total_blocks > 0) {
        const int32_t grain = std::max<int32_t>(4, total_blocks / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, total_blocks, grain, run_qkv);
    } else {
        run_qkv(0, total_blocks, 0);
    }

    auto do_tail = [&](float* dst, const QuantizedMatrixQ8& W, const float* bias, int32_t start) {
        for (int32_t r = start; r < W.out_dim; ++r) {
            float val = 0.0f;
#if MINI_HAS_TARGET_AVXVNNI
            if (use_vnni) {
                val = q8_dot_1row_vnni(
                    W.qs_data() + static_cast<std::size_t>(r) * W.padded_in_dim,
                    W.scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                    x_qs, x_sc, x_sum, groups_per_row);
            } else
#endif
            {
                val = q8_dot_1row_avx2(
                    W.qs_data() + static_cast<std::size_t>(r) * W.padded_in_dim,
                    W.scales_data() + static_cast<std::size_t>(r) * groups_per_row,
                    x_qs, x_sc, groups_per_row);
            }
            dst[r] = val + (bias ? bias[r] : 0.0f);
        }
    };
    do_tail(q, wq, bq, q_blocks * 4);
    do_tail(k, wk, bk, k_blocks * 4);
    do_tail(v, wv, bv, v_blocks * 4);
    (void)x_sum;
    (void)use_vnni;
}

void gemv_q8_0_gate_up_swiglu_avx2(
    float* out,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    const float* x,
    ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = w_gate.groups_per_row;
    const bool use_vnni = is_avx_vnni_enabled();
    std::vector<int8_t>  fallback_qs;
    std::vector<float>   fallback_sc;
    std::vector<int16_t> fallback_sum;
    int8_t*  x_qs  = scratch ? scratch->alloc_aligned<int8_t>(w_gate.padded_in_dim) : (fallback_qs.resize(w_gate.padded_in_dim), fallback_qs.data());
    float*   x_sc  = scratch ? scratch->alloc_aligned<float>(groups_per_row)        : (fallback_sc.resize(groups_per_row), fallback_sc.data());
    int16_t* x_sum = nullptr;
    if (use_vnni) {
        x_sum = scratch ? scratch->alloc_aligned<int16_t>(groups_per_row) : (fallback_sum.resize(groups_per_row), fallback_sum.data());
        quantize_vec_q8_0_with_sums_avx2(x, w_gate.in_dim, x_qs, x_sc, x_sum);
    } else {
        quantize_vec_q8_0_avx2(x, w_gate.in_dim, x_qs, x_sc);
    }

    const int32_t hidden_dim = w_gate.out_dim;
    const bool use_par = (static_cast<int64_t>(hidden_dim) * w_gate.padded_in_dim) >= 16384;
    const int8_t* wg_q = w_gate.qs_data();
    const float*  wg_s = w_gate.scales_data();
    const int8_t* wu_q = w_up.qs_data();
    const float*  wu_s = w_up.scales_data();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int32_t row_blocks = hidden_dim / 2;

    auto run_rb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t rb = b; rb < e; ++rb) {
            const int32_t r = rb * 2;
#if MINI_HAS_TARGET_AVXVNNI
            if (use_vnni) {
                q8_gate_up_swiglu_2rows_vnni(
                    out + r, wg_q, wg_s, wu_q, wu_s,
                    x_qs, x_sc, x_sum, r, w_gate.padded_in_dim, groups_per_row);
                continue;
            }
#endif
            const int8_t* g0 = wg_q + static_cast<std::size_t>(r) * w_gate.padded_in_dim;
            const int8_t* g1 = g0 + w_gate.padded_in_dim;
            const float* gs0 = wg_s + static_cast<std::size_t>(r) * groups_per_row;
            const float* gs1 = gs0 + groups_per_row;
            const int8_t* u0 = wu_q + static_cast<std::size_t>(r) * w_up.padded_in_dim;
            const int8_t* u1 = u0 + w_up.padded_in_dim;
            const float* us0 = wu_s + static_cast<std::size_t>(r) * groups_per_row;
            const float* us1 = us0 + groups_per_row;

            __m256 ag0 = _mm256_setzero_ps(), ag1 = _mm256_setzero_ps();
            __m256 au0 = _mm256_setzero_ps(), au1 = _mm256_setzero_ps();
            for (int32_t g = 0; g < groups_per_row; ++g) {
                const int32_t off = g * kQ8GroupSize;
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_qs + off));
                const float xs = x_sc[g];
                const __m256i vwg0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g0 + off));
                const __m256i vwg1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g1 + off));
                const __m256i vwu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u0 + off));
                const __m256i vwu1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u1 + off));

                ag0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vwg0, vwg0), _mm256_sign_epi8(vx, vwg0)), ones16)), _mm256_set1_ps(gs0[g] * xs), ag0);
                ag1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vwg1, vwg1), _mm256_sign_epi8(vx, vwg1)), ones16)), _mm256_set1_ps(gs1[g] * xs), ag1);
                au0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vwu0, vwu0), _mm256_sign_epi8(vx, vwu0)), ones16)), _mm256_set1_ps(us0[g] * xs), au0);
                au1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(vwu1, vwu1), _mm256_sign_epi8(vx, vwu1)), ones16)), _mm256_set1_ps(us1[g] * xs), au1);
            }
            const float gate0 = hsum_avx2_q(ag0), gate1 = hsum_avx2_q(ag1);
            const float up0 = hsum_avx2_q(au0), up1 = hsum_avx2_q(au1);
            out[r]     = (gate0 / (1.0f + std::exp(-gate0))) * up0;
            out[r + 1] = (gate1 / (1.0f + std::exp(-gate1))) * up1;
        }
    };
    if (use_par && row_blocks > 0) {
        const int32_t grain = std::max<int32_t>(4, row_blocks / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, row_blocks, grain, run_rb);
    } else {
        run_rb(0, row_blocks, 0);
    }

    if ((hidden_dim & 1) != 0) {
        const int32_t r = hidden_dim - 1;
        const float gate = q8_dot_1row_avx2(wg_q + static_cast<std::size_t>(r) * w_gate.padded_in_dim, wg_s + static_cast<std::size_t>(r) * groups_per_row, x_qs, x_sc, groups_per_row);
        const float up   = q8_dot_1row_avx2(wu_q + static_cast<std::size_t>(r) * w_up.padded_in_dim,   wu_s + static_cast<std::size_t>(r) * groups_per_row,   x_qs, x_sc, groups_per_row);
        out[r] = (gate / (1.0f + std::exp(-gate))) * up;
    }
    (void)use_vnni;
}

void quantize_rows_q8_0_avx2(
    const float* A, int32_t M, int32_t K, int32_t padded_k, int8_t* out_qs, float* out_sc) {
    const int32_t groups_per_row = padded_k / kQ8GroupSize;
    auto run_m = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t m = b; m < e; ++m) {
            quantize_vec_q8_0_avx2(
                A + static_cast<std::size_t>(m) * K, K,
                out_qs + static_cast<std::size_t>(m) * padded_k,
                out_sc + static_cast<std::size_t>(m) * groups_per_row);
        }
    };
    if (M >= 16) {
        ThreadPool::global().parallel_for_1d(0, M, 4, run_m);
    } else {
        run_m(0, M, 0);
    }
}

void quantize_rows_q8_0_with_sums_avx2(
    const float* A, int32_t M, int32_t K, int32_t padded_k,
    int8_t* out_qs, float* out_sc, int16_t* out_sums) {
    const int32_t groups_per_row = padded_k / kQ8GroupSize;
    auto run_m = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t m = b; m < e; ++m) {
            quantize_vec_q8_0_with_sums_avx2(
                A + static_cast<std::size_t>(m) * K, K,
                out_qs   + static_cast<std::size_t>(m) * padded_k,
                out_sc   + static_cast<std::size_t>(m) * groups_per_row,
                out_sums + static_cast<std::size_t>(m) * groups_per_row);
        }
    };
    if (M >= 16) {
        ThreadPool::global().parallel_for_1d(0, M, 4, run_m);
    } else {
        run_m(0, M, 0);
    }
}

void gemm_q8_0_prequant_avx2(
    float* C, const int8_t* a_qs, const float* a_sc, const QuantizedMatrixQ8& W, int32_t M,
    const int16_t* a_sums) {
    const int32_t N = W.out_dim;
    constexpr int32_t kTileN = 16;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t n_blocks = (N + kTileN - 1) / kTileN;
    const bool use_par = (static_cast<int64_t>(M) * N * W.padded_in_dim) >= 32768;
    const bool use_vnni = is_avx_vnni_enabled() && (a_sums != nullptr);

    if (n_blocks < 16 && m_blocks >= 4) {
        const int32_t total_tiles = m_blocks * n_blocks;
        const int32_t grain = std::max<int32_t>(1, total_tiles / 64);
        auto run_2d = [&](int32_t b, int32_t e, int32_t) {
            for (int32_t tile = b; tile < e; ++tile) {
                const int32_t nb = tile / m_blocks;
                const int32_t mb = tile % m_blocks;
                const int32_t m0 = mb * 4;
                const int32_t n0 = nb * kTileN;
                dispatch_q8_gemm_tile(C, a_qs, a_sc, a_sums, W, m0, std::min(4, M - m0), n0, std::min(N, n0 + kTileN), use_vnni);
            }
        };
        if (use_par) ThreadPool::global().parallel_for_1d(0, total_tiles, grain, run_2d);
        else run_2d(0, total_tiles, 0);
        return;
    }

    const int32_t grain = std::max<int32_t>(1, n_blocks / 64);
    auto run_nb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t nb = b; nb < e; ++nb) {
            const int32_t n0 = nb * kTileN;
            const int32_t n1 = std::min(N, n0 + kTileN);
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const int32_t m0 = mb * 4;
                dispatch_q8_gemm_tile(C, a_qs, a_sc, a_sums, W, m0, std::min(4, M - m0), n0, n1, use_vnni);
            }
        }
    };
    if (use_par) ThreadPool::global().parallel_for_1d(0, n_blocks, grain, run_nb);
    else run_nb(0, n_blocks, 0);
}

void gemm_q8_0_qkv_prequant_avx2(
    float* Q, float* K, float* V, const int8_t* a_qs, const float* a_sc,
    const QuantizedMatrixQ8& wq, const QuantizedMatrixQ8& wk, const QuantizedMatrixQ8& wv, int32_t M,
    const int16_t* a_sums) {
    constexpr int32_t kTileN = 16;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t nq = (wq.out_dim + kTileN - 1) / kTileN;
    const int32_t nk = (wk.out_dim + kTileN - 1) / kTileN;
    const int32_t nv = (wv.out_dim + kTileN - 1) / kTileN;
    const int32_t total = nq + nk + nv;
    const bool use_par = (static_cast<int64_t>(M) * (wq.out_dim + wk.out_dim + wv.out_dim) * wq.padded_in_dim) >= 32768;
    const bool use_vnni = is_avx_vnni_enabled() && (a_sums != nullptr);
    const int32_t grain = std::max<int32_t>(1, total / 64);

    auto run_nb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t nb = b; nb < e; ++nb) {
            float* C = nullptr;
            const QuantizedMatrixQ8* W = nullptr;
            int32_t lnb = nb;
            if (nb < nq) { C = Q; W = &wq; }
            else if (nb < nq + nk) { C = K; W = &wk; lnb = nb - nq; }
            else { C = V; W = &wv; lnb = nb - nq - nk; }
            const int32_t n0 = lnb * kTileN;
            const int32_t n1 = std::min(W->out_dim, n0 + kTileN);
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const int32_t m0 = mb * 4;
                dispatch_q8_gemm_tile(C, a_qs, a_sc, a_sums, *W, m0, std::min(4, M - m0), n0, n1, use_vnni);
            }
        }
    };
    if (use_par) ThreadPool::global().parallel_for_1d(0, total, grain, run_nb);
    else run_nb(0, total, 0);
}

void gemm_q8_0_gate_up_swiglu_prequant_avx2(
    float* HB, const int8_t* a_qs, const float* a_sc,
    const QuantizedMatrixQ8& w_gate, const QuantizedMatrixQ8& w_up, int32_t M,
    const int16_t* a_sums) {
    constexpr int32_t kTileN = 16;
    const int32_t N = w_gate.out_dim;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t n_blocks = (N + kTileN - 1) / kTileN;
    const bool use_par = (static_cast<int64_t>(M) * N * w_gate.padded_in_dim) >= 16384;
    const bool use_vnni = is_avx_vnni_enabled() && (a_sums != nullptr);
    const int32_t grain = std::max<int32_t>(1, n_blocks / 64);

    auto run_nb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t nb = b; nb < e; ++nb) {
            const int32_t n0 = nb * kTileN;
            const int32_t n1 = std::min(N, n0 + kTileN);
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const int32_t m0 = mb * 4;
                dispatch_q8_gate_up_swiglu_tile(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, std::min(4, M - m0), n0, n1, use_vnni);
            }
        }
    };
    if (use_par) ThreadPool::global().parallel_for_1d(0, n_blocks, grain, run_nb);
    else run_nb(0, n_blocks, 0);
}

void gemm_q8_0_avx2(float* C, const float* A, const QuantizedMatrixQ8& W, int32_t M, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const bool use_vnni = is_avx_vnni_enabled();
    const std::size_t a_qs_total = static_cast<std::size_t>(M) * W.padded_in_dim;
    const std::size_t a_sc_total = static_cast<std::size_t>(M) * W.groups_per_row;
    std::vector<int8_t>  fallback_qs;
    std::vector<float>   fallback_sc;
    std::vector<int16_t> fallback_sum;
    int8_t*  a_qs   = scratch ? scratch->alloc_aligned<int8_t>(a_qs_total) : (fallback_qs.resize(a_qs_total), fallback_qs.data());
    float*   a_sc   = scratch ? scratch->alloc_aligned<float>(a_sc_total)  : (fallback_sc.resize(a_sc_total), fallback_sc.data());
    int16_t* a_sums = nullptr;
    if (use_vnni) {
        a_sums = scratch ? scratch->alloc_aligned<int16_t>(a_sc_total) : (fallback_sum.resize(a_sc_total), fallback_sum.data());
        quantize_rows_q8_0_with_sums_avx2(A, M, W.in_dim, W.padded_in_dim, a_qs, a_sc, a_sums);
    } else {
        quantize_rows_q8_0_avx2(A, M, W.in_dim, W.padded_in_dim, a_qs, a_sc);
    }
    gemm_q8_0_prequant_avx2(C, a_qs, a_sc, W, M, a_sums);
}

// ---------------- Q4_0 W4A8 GEMV / Fused / GEMM ----------------

void gemv_q4_0_naive(float* y, const QuantizedMatrixQ4& W, const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t groups_per_row = W.groups_per_row;
    std::vector<int8_t> fallback_qs;
    std::vector<float>  fallback_sc;
    int8_t* x_qs = scratch ? scratch->alloc_aligned<int8_t>(W.padded_in_dim) : (fallback_qs.resize(W.padded_in_dim), fallback_qs.data());
    float*  x_sc = scratch ? scratch->alloc_aligned<float>(groups_per_row)   : (fallback_sc.resize(groups_per_row), fallback_sc.data());
    quantize_vec_q8_0(x, W.in_dim, x_qs, x_sc);

    const std::size_t row_qb = W.row_qs_bytes();
    const uint8_t*  wq_base = W.qs_data();
    const uint16_t* ws_base = W.scales_data();

    for (int32_t r = 0; r < W.out_dim; ++r) {
        const uint8_t*  w_q = wq_base + static_cast<std::size_t>(r) * row_qb;
        const uint16_t* w_s = ws_base + static_cast<std::size_t>(r) * groups_per_row;
        float sum = 0.0f;
        for (int32_t g = 0; g < groups_per_row; ++g) {
            const int32_t base = g * kQ4GroupSize;
            const uint8_t* gp = w_q + g * 16;
            int32_t isum = 0;
            for (int32_t j = 0; j < 16; ++j) {
                const int32_t q_lo = static_cast<int32_t>(gp[j] & 0x0F) - 8;
                const int32_t q_hi = static_cast<int32_t>((gp[j] >> 4) & 0x0F) - 8;
                isum += q_lo * static_cast<int32_t>(x_qs[base + j]);
                isum += q_hi * static_cast<int32_t>(x_qs[base + j + 16]);
            }
            sum += static_cast<float>(isum) * (fp16_to_fp32_q(w_s[g]) * x_sc[g]);
        }
        y[r] = sum;
    }
}

void gemv_q4_0_avx2(float* y, const QuantizedMatrixQ4& W, const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t gpr = W.groups_per_row;
    std::vector<int8_t>  fb_qs;
    std::vector<float>   fb_sc;
    std::vector<int16_t> fb_sum;
    int8_t*  x_qs  = scratch ? scratch->alloc_aligned<int8_t>(W.padded_in_dim) : (fb_qs.resize(W.padded_in_dim), fb_qs.data());
    float*   x_sc  = scratch ? scratch->alloc_aligned<float>(gpr)              : (fb_sc.resize(gpr), fb_sc.data());
    int16_t* x_sum = scratch ? scratch->alloc_aligned<int16_t>(gpr)            : (fb_sum.resize(gpr), fb_sum.data());
    quantize_vec_q8_0_with_sums_avx2(x, W.in_dim, x_qs, x_sc, x_sum);

    const bool use_par = (static_cast<int64_t>(W.out_dim) * W.padded_in_dim) >= 32768;
    const bool use_vnni = is_avx_vnni_enabled();
    const int32_t row_qb = static_cast<int32_t>(W.row_qs_bytes());
    const uint8_t*  wq_base = W.qs_data();
    const uint16_t* ws_base = W.scales_data();
    const int32_t row_blocks = W.out_dim / 4;

    auto run_rb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t rb = b; rb < e; ++rb) {
            const int32_t r = rb * 4;
#if MINI_HAS_TARGET_AVXVNNI
            if (use_vnni) {
                q4_dot_4rows_vnni(
                    y + r, wq_base + static_cast<std::size_t>(r) * row_qb,
                    ws_base + static_cast<std::size_t>(r) * gpr,
                    x_qs, x_sc, x_sum, row_qb, gpr);
                continue;
            }
#endif
            q4_dot_4rows_avx2(
                y + r, wq_base + static_cast<std::size_t>(r) * row_qb,
                ws_base + static_cast<std::size_t>(r) * gpr,
                x_qs, x_sc, x_sum, row_qb, gpr);
        }
    };
    if (use_par && row_blocks > 0) {
        const int32_t grain = std::max<int32_t>(4, row_blocks / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, row_blocks, grain, run_rb);
    } else {
        run_rb(0, row_blocks, 0);
    }

    for (int32_t r = row_blocks * 4; r < W.out_dim; ++r) {
#if MINI_HAS_TARGET_AVXVNNI
        if (use_vnni) {
            y[r] = q4_dot_1row_vnni(wq_base + static_cast<std::size_t>(r) * row_qb, ws_base + static_cast<std::size_t>(r) * gpr, x_qs, x_sc, x_sum, gpr);
            continue;
        }
#endif
        y[r] = q4_dot_1row_avx2(wq_base + static_cast<std::size_t>(r) * row_qb, ws_base + static_cast<std::size_t>(r) * gpr, x_qs, x_sc, x_sum, gpr);
    }
    (void)use_vnni;
}

void gemv_q4_0_qkv_avx2(
    float* q, float* k, float* v,
    const QuantizedMatrixQ4& wq, const QuantizedMatrixQ4& wk, const QuantizedMatrixQ4& wv,
    const float* bq, const float* bk, const float* bv,
    const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t gpr = wq.groups_per_row;
    std::vector<int8_t>  fb_qs;
    std::vector<float>   fb_sc;
    std::vector<int16_t> fb_sum;
    int8_t*  x_qs  = scratch ? scratch->alloc_aligned<int8_t>(wq.padded_in_dim) : (fb_qs.resize(wq.padded_in_dim), fb_qs.data());
    float*   x_sc  = scratch ? scratch->alloc_aligned<float>(gpr)               : (fb_sc.resize(gpr), fb_sc.data());
    int16_t* x_sum = scratch ? scratch->alloc_aligned<int16_t>(gpr)             : (fb_sum.resize(gpr), fb_sum.data());
    quantize_vec_q8_0_with_sums_avx2(x, wq.in_dim, x_qs, x_sc, x_sum);

    const bool use_vnni = is_avx_vnni_enabled();
    const int32_t q_blocks = wq.out_dim / 4;
    const int32_t k_blocks = wk.out_dim / 4;
    const int32_t v_blocks = wv.out_dim / 4;
    const int32_t total_blocks = q_blocks + k_blocks + v_blocks;
    const bool use_par = (static_cast<int64_t>(wq.out_dim + wk.out_dim + wv.out_dim) * wq.padded_in_dim) >= 32768;

    auto run_qkv = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t idx = b; idx < e; ++idx) {
            float* dst = nullptr;
            const QuantizedMatrixQ4* W = nullptr;
            const float* bias = nullptr;
            int32_t r = 0;
            if (idx < q_blocks) { r = idx * 4; dst = q + r; W = &wq; bias = bq ? (bq + r) : nullptr; }
            else if (idx < q_blocks + k_blocks) { r = (idx - q_blocks) * 4; dst = k + r; W = &wk; bias = bk ? (bk + r) : nullptr; }
            else { r = (idx - q_blocks - k_blocks) * 4; dst = v + r; W = &wv; bias = bv ? (bv + r) : nullptr; }
            const int32_t row_qb = static_cast<int32_t>(W->row_qs_bytes());
#if MINI_HAS_TARGET_AVXVNNI
            if (use_vnni) {
                q4_dot_4rows_vnni(dst, W->qs_data() + static_cast<std::size_t>(r) * row_qb, W->scales_data() + static_cast<std::size_t>(r) * gpr, x_qs, x_sc, x_sum, row_qb, gpr, bias);
                continue;
            }
#endif
            q4_dot_4rows_avx2(dst, W->qs_data() + static_cast<std::size_t>(r) * row_qb, W->scales_data() + static_cast<std::size_t>(r) * gpr, x_qs, x_sc, x_sum, row_qb, gpr, bias);
        }
    };
    if (use_par && total_blocks > 0) {
        const int32_t grain = std::max<int32_t>(4, total_blocks / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, total_blocks, grain, run_qkv);
    } else {
        run_qkv(0, total_blocks, 0);
    }

    auto do_tail = [&](float* dst, const QuantizedMatrixQ4& W, const float* bias, int32_t start) {
        const std::size_t row_qb = W.row_qs_bytes();
        for (int32_t r = start; r < W.out_dim; ++r) {
            float val = 0.0f;
#if MINI_HAS_TARGET_AVXVNNI
            if (use_vnni) val = q4_dot_1row_vnni(W.qs_data() + static_cast<std::size_t>(r) * row_qb, W.scales_data() + static_cast<std::size_t>(r) * gpr, x_qs, x_sc, x_sum, gpr);
            else
#endif
                val = q4_dot_1row_avx2(W.qs_data() + static_cast<std::size_t>(r) * row_qb, W.scales_data() + static_cast<std::size_t>(r) * gpr, x_qs, x_sc, x_sum, gpr);
            dst[r] = val + (bias ? bias[r] : 0.0f);
        }
    };
    do_tail(q, wq, bq, q_blocks * 4);
    do_tail(k, wk, bk, k_blocks * 4);
    do_tail(v, wv, bv, v_blocks * 4);
    (void)use_vnni;
}

void gemv_q4_0_gate_up_swiglu_avx2(
    float* out, const QuantizedMatrixQ4& w_gate, const QuantizedMatrixQ4& w_up,
    const float* x, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const int32_t gpr = w_gate.groups_per_row;
    std::vector<int8_t>  fb_qs;
    std::vector<float>   fb_sc;
    std::vector<int16_t> fb_sum;
    int8_t*  x_qs  = scratch ? scratch->alloc_aligned<int8_t>(w_gate.padded_in_dim) : (fb_qs.resize(w_gate.padded_in_dim), fb_qs.data());
    float*   x_sc  = scratch ? scratch->alloc_aligned<float>(gpr)                   : (fb_sc.resize(gpr), fb_sc.data());
    int16_t* x_sum = scratch ? scratch->alloc_aligned<int16_t>(gpr)                 : (fb_sum.resize(gpr), fb_sum.data());
    quantize_vec_q8_0_with_sums_avx2(x, w_gate.in_dim, x_qs, x_sc, x_sum);

    const int32_t hidden_dim = w_gate.out_dim;
    const int32_t row_qb = static_cast<int32_t>(w_gate.row_qs_bytes());
    const bool use_par = (static_cast<int64_t>(hidden_dim) * w_gate.padded_in_dim) >= 16384;
    const bool use_vnni = is_avx_vnni_enabled();
    const int32_t row_blocks = hidden_dim / 2;

    auto run_rb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t rb = b; rb < e; ++rb) {
            const int32_t r = rb * 2;
#if MINI_HAS_TARGET_AVXVNNI
            if (use_vnni) {
                q4_gate_up_swiglu_2rows_vnni(out + r, w_gate.qs_data(), w_gate.scales_data(), w_up.qs_data(), w_up.scales_data(), x_qs, x_sc, x_sum, r, row_qb, gpr);
                continue;
            }
#endif
            q4_gate_up_swiglu_2rows_avx2(out + r, w_gate.qs_data(), w_gate.scales_data(), w_up.qs_data(), w_up.scales_data(), x_qs, x_sc, x_sum, r, row_qb, gpr);
        }
    };
    if (use_par && row_blocks > 0) {
        const int32_t grain = std::max<int32_t>(4, row_blocks / std::max<int32_t>(1, get_num_threads() * 4));
        ThreadPool::global().parallel_for_1d(0, row_blocks, grain, run_rb);
    } else {
        run_rb(0, row_blocks, 0);
    }

    if ((hidden_dim & 1) != 0) {
        const int32_t r = hidden_dim - 1;
        const float gate = q4_dot_1row_avx2(w_gate.qs_data() + static_cast<std::size_t>(r) * row_qb, w_gate.scales_data() + static_cast<std::size_t>(r) * gpr, x_qs, x_sc, x_sum, gpr);
        const float up   = q4_dot_1row_avx2(w_up.qs_data()   + static_cast<std::size_t>(r) * row_qb, w_up.scales_data()   + static_cast<std::size_t>(r) * gpr, x_qs, x_sc, x_sum, gpr);
        out[r] = (gate / (1.0f + std::exp(-gate))) * up;
    }
    (void)use_vnni;
}

void gemm_q4_0_prequant_avx2(
    float* C, const int8_t* a_qs, const float* a_sc, const int16_t* a_sums,
    const QuantizedMatrixQ4& W, int32_t M) {
    const int32_t N = W.out_dim;
    constexpr int32_t kTileN = 16;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t n_blocks = (N + kTileN - 1) / kTileN;
    const bool use_par = (static_cast<int64_t>(M) * N * W.padded_in_dim) >= 32768;
    const bool use_vnni = is_avx_vnni_enabled();

    if (n_blocks < 16 && m_blocks >= 4) {
        const int32_t total_tiles = m_blocks * n_blocks;
        const int32_t grain = std::max<int32_t>(1, total_tiles / 64);
        auto run_2d = [&](int32_t b, int32_t e, int32_t) {
            for (int32_t tile = b; tile < e; ++tile) {
                const int32_t nb = tile / m_blocks;
                const int32_t mb = tile % m_blocks;
                const int32_t m0 = mb * 4;
                const int32_t n0 = nb * kTileN;
                dispatch_q4_gemm_tile(C, a_qs, a_sc, a_sums, W, m0, std::min(4, M - m0), n0, std::min(N, n0 + kTileN), use_vnni);
            }
        };
        if (use_par) ThreadPool::global().parallel_for_1d(0, total_tiles, grain, run_2d);
        else run_2d(0, total_tiles, 0);
        return;
    }

    const int32_t grain = std::max<int32_t>(1, n_blocks / 64);
    auto run_nb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t nb = b; nb < e; ++nb) {
            const int32_t n0 = nb * kTileN;
            const int32_t n1 = std::min(N, n0 + kTileN);
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const int32_t m0 = mb * 4;
                dispatch_q4_gemm_tile(C, a_qs, a_sc, a_sums, W, m0, std::min(4, M - m0), n0, n1, use_vnni);
            }
        }
    };
    if (use_par) ThreadPool::global().parallel_for_1d(0, n_blocks, grain, run_nb);
    else run_nb(0, n_blocks, 0);
}

void gemm_q4_0_qkv_prequant_avx2(
    float* Q, float* K, float* V, const int8_t* a_qs, const float* a_sc, const int16_t* a_sums,
    const QuantizedMatrixQ4& wq, const QuantizedMatrixQ4& wk, const QuantizedMatrixQ4& wv, int32_t M) {
    constexpr int32_t kTileN = 16;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t nq = (wq.out_dim + kTileN - 1) / kTileN;
    const int32_t nk = (wk.out_dim + kTileN - 1) / kTileN;
    const int32_t nv = (wv.out_dim + kTileN - 1) / kTileN;
    const int32_t total = nq + nk + nv;
    const bool use_par = (static_cast<int64_t>(M) * (wq.out_dim + wk.out_dim + wv.out_dim) * wq.padded_in_dim) >= 32768;
    const bool use_vnni = is_avx_vnni_enabled();
    const int32_t grain = std::max<int32_t>(1, total / 64);

    auto run_nb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t nb = b; nb < e; ++nb) {
            float* C = nullptr;
            const QuantizedMatrixQ4* W = nullptr;
            int32_t lnb = nb;
            if (nb < nq) { C = Q; W = &wq; }
            else if (nb < nq + nk) { C = K; W = &wk; lnb = nb - nq; }
            else { C = V; W = &wv; lnb = nb - nq - nk; }
            const int32_t n0 = lnb * kTileN;
            const int32_t n1 = std::min(W->out_dim, n0 + kTileN);
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const int32_t m0 = mb * 4;
                dispatch_q4_gemm_tile(C, a_qs, a_sc, a_sums, *W, m0, std::min(4, M - m0), n0, n1, use_vnni);
            }
        }
    };
    if (use_par) ThreadPool::global().parallel_for_1d(0, total, grain, run_nb);
    else run_nb(0, total, 0);
}

void gemm_q4_0_gate_up_swiglu_prequant_avx2(
    float* HB, const int8_t* a_qs, const float* a_sc, const int16_t* a_sums,
    const QuantizedMatrixQ4& w_gate, const QuantizedMatrixQ4& w_up, int32_t M) {
    constexpr int32_t kTileN = 16;
    const int32_t N = w_gate.out_dim;
    const int32_t m_blocks = (M + 3) / 4;
    const int32_t n_blocks = (N + kTileN - 1) / kTileN;
    const bool use_par = (static_cast<int64_t>(M) * N * w_gate.padded_in_dim) >= 16384;
    const bool use_vnni = is_avx_vnni_enabled();
    const int32_t grain = std::max<int32_t>(1, n_blocks / 64);

    auto run_nb = [&](int32_t b, int32_t e, int32_t) {
        for (int32_t nb = b; nb < e; ++nb) {
            const int32_t n0 = nb * kTileN;
            const int32_t n1 = std::min(N, n0 + kTileN);
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const int32_t m0 = mb * 4;
                dispatch_q4_gate_up_swiglu_tile(HB, a_qs, a_sc, a_sums, w_gate, w_up, m0, std::min(4, M - m0), n0, n1, use_vnni);
            }
        }
    };
    if (use_par) ThreadPool::global().parallel_for_1d(0, n_blocks, grain, run_nb);
    else run_nb(0, n_blocks, 0);
}

void gemm_q4_0_avx2(float* C, const float* A, const QuantizedMatrixQ4& W, int32_t M, ArenaAllocator* scratch) {
    ArenaScope scope(scratch);
    const std::size_t a_qs_total  = static_cast<std::size_t>(M) * W.padded_in_dim;
    const std::size_t a_sc_total  = static_cast<std::size_t>(M) * W.groups_per_row;
    std::vector<int8_t>  fb_qs;
    std::vector<float>   fb_sc;
    std::vector<int16_t> fb_sum;
    int8_t*  a_qs   = scratch ? scratch->alloc_aligned<int8_t>(a_qs_total)  : (fb_qs.resize(a_qs_total), fb_qs.data());
    float*   a_sc   = scratch ? scratch->alloc_aligned<float>(a_sc_total)   : (fb_sc.resize(a_sc_total), fb_sc.data());
    int16_t* a_sums = scratch ? scratch->alloc_aligned<int16_t>(a_sc_total) : (fb_sum.resize(a_sc_total), fb_sum.data());
    quantize_rows_q8_0_with_sums_avx2(A, M, W.in_dim, W.padded_in_dim, a_qs, a_sc, a_sums);
    gemm_q4_0_prequant_avx2(C, a_qs, a_sc, a_sums, W, M);
}

} // namespace mini_infer
