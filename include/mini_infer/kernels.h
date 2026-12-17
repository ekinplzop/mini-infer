#pragma once

#include "mini_infer/config.h"
#include "mini_infer/memory.h"
#include <cstddef>
#include <cstdint>

namespace mini_infer {

constexpr int32_t kQ8GroupSize = 32;

/**
 * Symmetric group-wise INT8 (Q8_0) quantized matrix stored row-major.
 * Supports either owned aligned buffers (`qs`, `scales`) or zero-copy
 * mmap views (`qs_view`, `scales_view`).
 * Memory footprint: ~1.125 bytes/weight (3.55x reduction vs FP32).
 */
struct QuantizedMatrixQ8 {
    int32_t out_dim        = 0;
    int32_t in_dim         = 0;
    int32_t padded_in_dim  = 0;
    int32_t groups_per_row = 0;

    AlignedPtr<int8_t> qs;
    AlignedPtr<float>  scales;

    const int8_t* qs_view     = nullptr;
    const float*  scales_view = nullptr;

    const int8_t* qs_data() const noexcept { return qs_view ? qs_view : qs.get(); }
    const float*  scales_data() const noexcept { return scales_view ? scales_view : scales.get(); }

    std::size_t memory_bytes() const noexcept {
        return static_cast<std::size_t>(out_dim) * padded_in_dim * sizeof(int8_t)
             + static_cast<std::size_t>(out_dim) * groups_per_row * sizeof(float);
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

// ---------------- AVX2 + FMA + OpenMP Kernels ----------------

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

// ---------------- Q8_0 INT8 Quantization & Kernels ----------------

QuantizedMatrixQ8 quantize_fp32_to_q8_0(const float* W, int32_t out_dim, int32_t in_dim, QuantStats* stats = nullptr);
void quantize_vec_q8_0(const float* x, int32_t dim, int8_t* out_qs, float* out_scales);
void quantize_vec_q8_0_avx2(const float* x, int32_t dim, int8_t* out_qs, float* out_scales);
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

void gemm_q8_0_prequant_avx2(
    float* C,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& W,
    int32_t M);

void gemm_q8_0_qkv_prequant_avx2(
    float* Q,
    float* K,
    float* V,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& wq,
    const QuantizedMatrixQ8& wk,
    const QuantizedMatrixQ8& wv,
    int32_t M);

void gemm_q8_0_gate_up_swiglu_prequant_avx2(
    float* HB,
    const int8_t* a_qs,
    const float* a_sc,
    const QuantizedMatrixQ8& w_gate,
    const QuantizedMatrixQ8& w_up,
    int32_t M);

} // namespace mini_infer
