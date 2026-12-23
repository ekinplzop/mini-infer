#pragma once

#include "mini_infer/config.h"
#include "mini_infer/memory.h"
#include <cstddef>
#include <cstdint>

namespace mini_infer {

constexpr int32_t kQ8GroupSize = 32;
constexpr int32_t kQ4GroupSize = 32;

// ---------------- Runtime CPUID Feature Dispatch ----------------

bool cpu_supports_avx_vnni() noexcept;
bool is_avx_vnni_enabled() noexcept;
void set_avx_vnni_enabled(bool enabled) noexcept;

int32_t q8_group_dot_avx2(const int8_t* w, const int8_t* x) noexcept;
int32_t q8_group_dot_vnni(const int8_t* w, int16_t x_sum, const int8_t* x) noexcept;

/**
 * Symmetric group-wise INT8 (Q8_0) quantized matrix stored row-major.
 * Supports either owned aligned buffers (`qs`, `scales`) or zero-copy
 * mmap views (`qs_view`, `scales_view`).
 * AVX-VNNI `_mm256_dpbusd_epi32` shifts weights in-register (`w + 128`) and
 * compensates via per-activation `x_sum` (`sum_{i=0..31} x_q[g, i]`) with zero
 * extra weight memory overhead or DRAM traffic.
 * Memory footprint: ~1.125 bytes/weight (3.55x reduction vs FP32).
 */
struct QuantizedMatrixQ8 {
    int32_t out_dim        = 0;
    int32_t in_dim         = 0;
    int32_t padded_in_dim  = 0;
    int32_t groups_per_row = 0;

    AlignedPtr<int8_t>  qs;
    AlignedPtr<float>   scales;

    const int8_t* qs_view     = nullptr;
    const float*  scales_view = nullptr;

    const int8_t*  qs_data() const noexcept { return qs_view ? qs_view : qs.get(); }
    const float*   scales_data() const noexcept { return scales_view ? scales_view : scales.get(); }

    std::size_t memory_bytes() const noexcept {
        return static_cast<std::size_t>(out_dim) * padded_in_dim * sizeof(int8_t)
             + static_cast<std::size_t>(out_dim) * groups_per_row * sizeof(float);
    }

    std::size_t fp32_bytes() const noexcept {
        return static_cast<std::size_t>(out_dim) * in_dim * sizeof(float);
    }
};

/**
 * Group-wise 4-bit (Q4_0) quantized matrix stored row-major (W4A8).
 * Layout per 32-element group (18 bytes = 7.11x reduction vs FP32):
 *   - `qs`: 16 bytes split-half packed uint4 values in [0, 15], byte[j] = q[j] | (q[j+16] << 4)
 *   - `scales`: 1 IEEE FP16 scale (`uint16_t`), dequantized value = (q - 8) * fp16_to_fp32(scale)
 */
struct QuantizedMatrixQ4 {
    int32_t out_dim        = 0;
    int32_t in_dim         = 0;
    int32_t padded_in_dim  = 0;
    int32_t groups_per_row = 0;

    AlignedPtr<uint8_t>  qs;
    AlignedPtr<uint16_t> scales;

    const uint8_t*  qs_view     = nullptr;
    const uint16_t* scales_view = nullptr;

    const uint8_t*  qs_data() const noexcept { return qs_view ? qs_view : qs.get(); }
    const uint16_t* scales_data() const noexcept { return scales_view ? scales_view : scales.get(); }
    std::size_t row_qs_bytes() const noexcept { return static_cast<std::size_t>(padded_in_dim / 2); }

    std::size_t memory_bytes() const noexcept {
        return static_cast<std::size_t>(out_dim) * row_qs_bytes()
             + static_cast<std::size_t>(out_dim) * groups_per_row * sizeof(uint16_t);
    }

    std::size_t fp32_bytes() const noexcept {
        return static_cast<std::size_t>(out_dim) * in_dim * sizeof(float);
    }
};

struct QuantizedVectorQ8 {
    int32_t padded_dim = 0;
    int32_t num_groups = 0;
    AlignedPtr<int8_t> qs;
    AlignedPtr<float>  scales;
};

struct QuantStats {
    double mse               = 0.0;
    double cosine_sim        = 0.0;
    double compression_ratio = 0.0;
};

// ---------------- Naive Scalar Reference Kernels ----------------

void rmsnorm_naive(float* out, const float* x, const float* weight, int32_t size, float eps);
void softmax_naive(float* x, int32_t size);
void rope_naive(float* q, float* k, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, int32_t pos, float theta);
void swiglu_naive(float* out, const float* gate, const float* up, int32_t size);

// RoPE using precomputed [head_dim / 2] cos/sin table row (rotate_half style)
void rope_apply_cached(
    float* q,
    float* k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    const float* cos_row,
    const float* sin_row);

// y[out_dim] = W[out_dim, in_dim] * x[in_dim]
void gemv_fp32_naive(float* y, const float* W, const float* x, int32_t out_dim, int32_t in_dim);

// C[M, N] = A[M, K] * W[N, K]^T
void gemm_fp32_naive(float* C, const float* A, const float* W, int32_t M, int32_t N, int32_t K);

// ---------------- AVX2 + FMA + ThreadPool Kernels ----------------

void rmsnorm_avx2(float* out, const float* x, const float* weight, int32_t size, float eps);
void softmax_avx2(float* x, int32_t size);
void rope_avx2(float* q, float* k, int32_t n_heads, int32_t n_kv_heads, int32_t head_dim, int32_t pos, float theta);
void swiglu_avx2(float* out, const float* gate, const float* up, int32_t size);

void gemv_fp32_avx2(float* y, const float* W, const float* x, int32_t out_dim, int32_t in_dim);
void gemm_fp32_avx2(float* C, const float* A, const float* W, int32_t M, int32_t N, int32_t K);

void gemv_fp32_qkv_avx2(
    float* q, float* k, float* v,
    const float* wq, const float* wk, const float* wv,
    const float* bq, const float* bk, const float* bv,
    const float* x, int32_t dim, int32_t kv_dim);

void gemv_fp32_gate_up_swiglu_avx2(
    float* out, const float* w_gate, const float* w_up,
    const float* x, int32_t hidden_dim, int32_t dim);

// ---------------- Q8_0 INT8 Quantization & Kernels (AVX2 / AVX-VNNI) ----------------

QuantizedMatrixQ8 quantize_fp32_to_q8_0(const float* W, int32_t out_dim, int32_t in_dim, QuantStats* stats = nullptr);
void quantize_vec_q8_0(const float* x, int32_t dim, int8_t* out_qs, float* out_scales);
void quantize_vec_q8_0_avx2(const float* x, int32_t dim, int8_t* out_qs, float* out_scales);
void quantize_vec_q8_0_with_sums_avx2(const float* x, int32_t dim, int8_t* out_qs, float* out_scales, int16_t* out_sums);
void dequantize_row_q8_0(float* out, const QuantizedMatrixQ8& W, int32_t row);

void gemv_q8_0_naive(float* y, const QuantizedMatrixQ8& W, const float* x, ArenaAllocator* scratch = nullptr);
void gemv_q8_0_avx2(float* y, const QuantizedMatrixQ8& W, const float* x, ArenaAllocator* scratch = nullptr);
void gemm_q8_0_avx2(float* C, const float* A, const QuantizedMatrixQ8& W, int32_t M, ArenaAllocator* scratch = nullptr);

void gemv_q8_0_qkv_avx2(
    float* q, float* k, float* v,
    const QuantizedMatrixQ8& wq, const QuantizedMatrixQ8& wk, const QuantizedMatrixQ8& wv,
    const float* bq, const float* bk, const float* bv,
    const float* x, ArenaAllocator* scratch = nullptr);

void gemv_q8_0_gate_up_swiglu_avx2(
    float* out,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    const float* x,
    ArenaAllocator* scratch = nullptr);

void quantize_rows_q8_0_avx2(
    const float* A,
    int32_t M,
    int32_t K,
    int32_t padded_k,
    int8_t* out_qs,
    float* out_sc);

void quantize_rows_q8_0_with_sums_avx2(
    const float* A,
    int32_t M,
    int32_t K,
    int32_t padded_k,
    int8_t* out_qs,
    float* out_sc,
    int16_t* out_sums);

void gemm_q8_0_prequant_avx2(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& W,
    int32_t M,
    const int16_t* a_sums = nullptr);

void gemm_q8_0_qkv_prequant_avx2(
    float* Q,
    float* K,
    float* V,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& wq,
    const QuantizedMatrixQ8& wk,
    const QuantizedMatrixQ8& wv,
    int32_t M,
    const int16_t* a_sums = nullptr);

void gemm_q8_0_gate_up_swiglu_prequant_avx2(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    int32_t M,
    const int16_t* a_sums = nullptr);

// ---------------- Q4_0 W4A8 Quantization & Kernels (AVX2 / AVX-VNNI) ----------------

QuantizedMatrixQ4 quantize_fp32_to_q4_0(const float* W, int32_t out_dim, int32_t in_dim, QuantStats* stats = nullptr);
void dequantize_row_q4_0(float* out, const QuantizedMatrixQ4& W, int32_t row);

void gemv_q4_0_naive(float* y, const QuantizedMatrixQ4& W, const float* x, ArenaAllocator* scratch = nullptr);
void gemv_q4_0_avx2(float* y, const QuantizedMatrixQ4& W, const float* x, ArenaAllocator* scratch = nullptr);
void gemm_q4_0_avx2(float* C, const float* A, const QuantizedMatrixQ4& W, int32_t M, ArenaAllocator* scratch = nullptr);

void gemv_q4_0_qkv_avx2(
    float* q, float* k, float* v,
    const QuantizedMatrixQ4& wq, const QuantizedMatrixQ4& wk, const QuantizedMatrixQ4& wv,
    const float* bq, const float* bk, const float* bv,
    const float* x, ArenaAllocator* scratch = nullptr);

void gemv_q4_0_gate_up_swiglu_avx2(
    float* out,
    const QuantizedMatrixQ4& w_gate,
    const QuantizedMatrixQ4& w_up,
    const float* x,
    ArenaAllocator* scratch = nullptr);

void gemm_q4_0_prequant_avx2(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ4& W,
    int32_t M);

void gemm_q4_0_qkv_prequant_avx2(
    float* Q,
    float* K,
    float* V,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ4& wq,
    const QuantizedMatrixQ4& wk,
    const QuantizedMatrixQ4& wv,
    int32_t M);

void gemm_q4_0_gate_up_swiglu_prequant_avx2(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const int16_t* a_sums,
    const QuantizedMatrixQ4& w_gate,
    const QuantizedMatrixQ4& w_up,
    int32_t M);

} // namespace mini_infer
