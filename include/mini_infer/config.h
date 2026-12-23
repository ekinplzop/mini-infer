#pragma once

#include <cstdint>
#include <string>

namespace mini_infer {

enum class BackendType : uint8_t {
    NAIVE_FP32 = 0,
    AVX2_FP32  = 1,
    AVX2_INT8  = 2,
    AVX2_Q4    = 3,
};

inline const char* backend_name(BackendType b) {
    switch (b) {
        case BackendType::NAIVE_FP32: return "NAIVE_FP32";
        case BackendType::AVX2_FP32:  return "AVX2_FP32";
        case BackendType::AVX2_INT8:  return "AVX2_INT8";
        case BackendType::AVX2_Q4:    return "AVX2_Q4";
    }
    return "UNKNOWN";
}

enum class QuantType : uint32_t {
    NONE_FP32 = 0,
    Q8_0      = 1,
    Q4_0      = 2,
};

enum class KVDType : uint8_t {
    FP32 = 0,
    FP16 = 1,
};

inline const char* kv_dtype_name(KVDType d) {
    return (d == KVDType::FP16) ? "FP16" : "FP32";
}

struct RopeScalingConfig {
    bool  enabled                          = false;
    float factor                           = 1.0f;
    float low_freq_factor                  = 1.0f;
    float high_freq_factor                 = 1.0f;
    float original_max_position_embeddings = 8192.0f;
};

struct ModelConfig {
    int32_t dim          = 128;
    int32_t hidden_dim   = 384;
    int32_t n_layers     = 2;
    int32_t n_heads      = 4;
    int32_t n_kv_heads   = 2;
    int32_t vocab_size   = 512;
    int32_t max_seq_len  = 256;
    float   rms_norm_eps = 1e-5f;
    float   rope_theta   = 10000.0f;
    int32_t kv_block_size = 16;
    KVDType kv_dtype      = KVDType::FP32;
    QuantType quant_type = QuantType::NONE_FP32;
    int32_t group_size   = 32;

    int32_t head_dim() const { return dim / n_heads; }
    int32_t kv_dim() const { return n_kv_heads * head_dim(); }
    int32_t kv_mul() const { return n_heads / n_kv_heads; }
};

} // namespace mini_infer
