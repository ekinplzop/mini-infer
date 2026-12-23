#include "mini_infer/llama_model.h"
#include "mini_infer/minf_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace mini_infer {

namespace {

inline std::size_t align_up_64(std::size_t val) {
    return (val + 63) & ~static_cast<std::size_t>(63);
}

std::size_t compute_total_fp32_floats(const ModelConfig& cfg, bool tie_embeddings) {
    const std::size_t dim = static_cast<std::size_t>(cfg.dim);
    const std::size_t kv_dim = static_cast<std::size_t>(cfg.kv_dim());
    const std::size_t hidden = static_cast<std::size_t>(cfg.hidden_dim);
    const std::size_t vocab = static_cast<std::size_t>(cfg.vocab_size);

    std::size_t total = vocab * dim; // token_embedding
    const std::size_t per_layer =
        dim                  // attn_norm
        + dim * dim          // wq
        + kv_dim * dim       // wk
        + kv_dim * dim       // wv
        + dim * dim          // wo
        + dim                // ffn_norm
        + hidden * dim       // w_gate
        + hidden * dim       // w_up
        + dim * hidden;      // w_down
    total += static_cast<std::size_t>(cfg.n_layers) * per_layer;
    total += dim; // final_norm
    if (!tie_embeddings) {
        total += vocab * dim; // lm_head
    }
    return total;
}

void vec_add_inplace(float* dst, const float* src, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        dst[i] += src[i];
    }
}

void write_bin_file(const std::string& path, const float* data, std::size_t count, bool append = false) {
    const auto mode = append ? (std::ios::binary | std::ios::app) : (std::ios::binary | std::ios::trunc);
    std::ofstream out(path, mode);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open dump file: " + path);
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
}

std::string entry_name_str(const MinfTensorEntry& e) {
    std::size_t len = 0;
    while (len < sizeof(e.name) && e.name[len] != '\0') {
        ++len;
    }
    return std::string(e.name, len);
}

} // namespace

LlamaModel::LlamaModel(const ModelConfig& cfg, BackendType backend)
    : cfg_(cfg),
      backend_(backend),
      tokenizer_(cfg.vocab_size),
      arena_(0) {
    init_arena(std::min<int32_t>(cfg.max_seq_len, kPrefillChunkSize));
    init_rope_cache();
}

void LlamaModel::init_arena(int32_t max_batch_tokens) {
    const std::size_t max_m = static_cast<std::size_t>(std::max<int32_t>(1, max_batch_tokens));
    const std::size_t dim = static_cast<std::size_t>(cfg_.dim);
    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.kv_dim());
    const std::size_t hidden = static_cast<std::size_t>(cfg_.hidden_dim);
    const std::size_t q8_pad = static_cast<std::size_t>(std::max(dim, hidden) + 64);
    const std::size_t max_seq = static_cast<std::size_t>(std::max<int32_t>(cfg_.max_seq_len, 4096));
    const std::size_t batch_attn_scores =
        static_cast<std::size_t>(std::max<int32_t>(cfg_.n_heads, 1)) * 16 * std::min<std::size_t>(max_seq, 4096);
    const std::size_t score_floats = std::max<std::size_t>(max_seq, batch_attn_scores);

    const std::size_t bytes =
        (max_m * (5 * dim + 2 * kv_dim + 2 * hidden) + score_floats + 8192) * sizeof(float)
        + max_m * q8_pad * sizeof(int8_t)
        + max_m * (q8_pad / kQ8GroupSize + 16) * (sizeof(float) + sizeof(int16_t))
        + 64 * 1024;
    arena_ = ArenaAllocator(bytes);
}

std::vector<double> LlamaModel::compute_rope_inv_freq(
    int32_t head_dim,
    float rope_theta,
    const RopeScalingConfig& rs) {
    const int32_t half_dim = head_dim / 2;
    const double theta = static_cast<double>(rope_theta);
    const double d_head = static_cast<double>(head_dim);
    std::vector<double> inv_freq(half_dim);

    constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
    const double factor = static_cast<double>(rs.factor);
    const double low_freq_factor = static_cast<double>(rs.low_freq_factor);
    const double high_freq_factor = static_cast<double>(rs.high_freq_factor);
    const double old_ctx = static_cast<double>(rs.original_max_position_embeddings);
    const bool apply_llama3 = rs.enabled && factor > 0.0 && low_freq_factor > 0.0 && high_freq_factor > low_freq_factor;
    const double low_freq_wavelen = apply_llama3 ? (old_ctx / low_freq_factor) : 0.0;
    const double high_freq_wavelen = apply_llama3 ? (old_ctx / high_freq_factor) : 0.0;

    for (int32_t i = 0; i < half_dim; ++i) {
        double freq = 1.0 / std::pow(theta, static_cast<double>(2 * i) / d_head);
        if (apply_llama3) {
            const double wavelen = kTwoPi / freq;
            if (wavelen > low_freq_wavelen) {
                freq /= factor;
            } else if (wavelen >= high_freq_wavelen) {
                const double smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                freq = (1.0 - smooth) * (freq / factor) + smooth * freq;
            }
        }
        inv_freq[i] = freq;
    }
    return inv_freq;
}

void LlamaModel::set_rope_scaling(const RopeScalingConfig& rs) {
    rope_scaling_ = rs;
    init_rope_cache();
}

void LlamaModel::init_rope_cache() {
    const int32_t half_dim = cfg_.head_dim() / 2;
    const int32_t max_pos = std::max<int32_t>(1, cfg_.max_seq_len);
    rope_cos_.resize(static_cast<std::size_t>(max_pos) * half_dim);
    rope_sin_.resize(static_cast<std::size_t>(max_pos) * half_dim);

    const std::vector<double> inv_freq = compute_rope_inv_freq(cfg_.head_dim(), cfg_.rope_theta, rope_scaling_);

    for (int32_t pos = 0; pos < max_pos; ++pos) {
        float* c_row = rope_cos_.data() + static_cast<std::size_t>(pos) * half_dim;
        float* s_row = rope_sin_.data() + static_cast<std::size_t>(pos) * half_dim;
        const double d_pos = static_cast<double>(pos);
        for (int32_t i = 0; i < half_dim; ++i) {
            const double angle = d_pos * inv_freq[i];
            c_row[i] = static_cast<float>(std::cos(angle));
            s_row[i] = static_cast<float>(std::sin(angle));
        }
    }
}

void LlamaModel::bind_fp32_pointers(const float* ptr, bool tie_embeddings) {
    tie_embeddings_ = tie_embeddings;
    const std::size_t dim = static_cast<std::size_t>(cfg_.dim);
    const std::size_t kv_dim = static_cast<std::size_t>(cfg_.kv_dim());
    const std::size_t hidden = static_cast<std::size_t>(cfg_.hidden_dim);
    const std::size_t vocab = static_cast<std::size_t>(cfg_.vocab_size);

    token_embedding_ = ptr;
    ptr += vocab * dim;

    layers_fp32_.resize(cfg_.n_layers);
    for (int32_t l = 0; l < cfg_.n_layers; ++l) {
        auto& lw = layers_fp32_[l];
        lw.attn_norm = ptr; ptr += dim;
        lw.wq        = ptr; ptr += dim * dim;
        lw.wk        = ptr; ptr += kv_dim * dim;
        lw.wv        = ptr; ptr += kv_dim * dim;
        lw.bq        = nullptr;
        lw.bk        = nullptr;
        lw.bv        = nullptr;
        lw.wo        = ptr; ptr += dim * dim;
        lw.ffn_norm  = ptr; ptr += dim;
        lw.w_gate    = ptr; ptr += hidden * dim;
        lw.w_up      = ptr; ptr += hidden * dim;
        lw.w_down    = ptr; ptr += dim * hidden;
    }

    final_norm_ = ptr; ptr += dim;
    if (tie_embeddings) {
        lm_head_ = token_embedding_;
    } else {
        lm_head_ = ptr;
    }
    total_fp32_floats_ = compute_total_fp32_floats(cfg_, tie_embeddings);
}

MinfInspectReport LlamaModel::inspect_minf_v2(const std::string& path) {
    MMapFile mm(path);
    if (mm.size() < sizeof(MinfHeader)) {
        throw std::runtime_error("Invalid .minf file (too small): " + path);
    }

    MinfInspectReport report;
    report.file_size_bytes = mm.size();
    std::memcpy(&report.header, mm.data(), sizeof(MinfHeader));
    if (report.header.magic != kMinfMagic || report.header.version != kMinfVersionV2) {
        throw std::runtime_error("inspect_minf_v2 requires .minf version 2: " + path);
    }

    const std::size_t dir_bytes = static_cast<std::size_t>(report.header.tensor_count) * sizeof(MinfTensorEntry);
    if (sizeof(MinfHeader) + dir_bytes > mm.size()) {
        throw std::runtime_error("Corrupted .minf v2 directory bounds");
    }

    const auto* entries = reinterpret_cast<const MinfTensorEntry*>(mm.data() + sizeof(MinfHeader));
    report.tensors.reserve(report.header.tensor_count);
    report.all_valid = true;

    for (uint32_t i = 0; i < report.header.tensor_count; ++i) {
        const MinfTensorEntry& e = entries[i];
        TensorInspectInfo info;
        info.name = entry_name_str(e);
        info.dtype = static_cast<MinfDType>(e.dtype);
        for (uint32_t d = 0; d < std::min<uint32_t>(e.ndim, 4); ++d) {
            info.shape.push_back(e.shape[d]);
        }
        info.offset = e.offset;
        info.nbytes = e.nbytes;
        info.crc32_header = e.crc32;
        info.aligned_64 = ((e.offset % 64) == 0);

        if (e.offset > mm.size() || e.nbytes > mm.size() - e.offset) {
            info.crc_ok = false;
            report.all_valid = false;
        } else {
            info.crc32_computed = compute_crc32(mm.data() + e.offset, static_cast<std::size_t>(e.nbytes));
            info.crc_ok = (info.crc32_computed == info.crc32_header);
            if (!info.crc_ok || !info.aligned_64) {
                report.all_valid = false;
            }
            const uint64_t end_off = e.offset + e.nbytes;
            if (end_off > report.payload_end_bytes) {
                report.payload_end_bytes = end_off;
            }
        }
        report.tensors.push_back(std::move(info));
    }

    return report;
}

std::unique_ptr<LlamaModel> LlamaModel::load_from_minf(
    const std::string& path,
    BackendType backend,
    bool build_int8) {
    MMapFile mm(path);
    if (mm.size() < sizeof(MinfHeader)) {
        throw std::runtime_error("Invalid .minf file (too small): " + path);
    }

    MinfHeader hdr{};
    std::memcpy(&hdr, mm.data(), sizeof(MinfHeader));
    if (hdr.magic != kMinfMagic || (hdr.version != kMinfVersion && hdr.version != kMinfVersionV2)) {
        throw std::runtime_error("Invalid .minf magic or unsupported version: " + path);
    }

    ModelConfig cfg;
    cfg.dim          = hdr.dim;
    cfg.hidden_dim   = hdr.hidden_dim;
    cfg.n_layers     = hdr.n_layers;
    cfg.n_heads      = hdr.n_heads;
    cfg.n_kv_heads   = hdr.n_kv_heads;
    cfg.vocab_size   = hdr.vocab_size;
    cfg.max_seq_len  = hdr.max_seq_len;
    cfg.rms_norm_eps = hdr.rms_norm_eps;
    cfg.rope_theta   = hdr.rope_theta;

    auto model = std::unique_ptr<LlamaModel>(new LlamaModel(cfg, backend));
    model->mmap_file_ = std::move(mm);
    const uint8_t* base = model->mmap_file_.data();

    if (hdr.version == kMinfVersion) {
        std::size_t offset = sizeof(MinfHeader);
        if (hdr.has_vocab) {
            std::vector<std::string> vocab;
            vocab.reserve(cfg.vocab_size);
            for (int32_t i = 0; i < cfg.vocab_size; ++i) {
                if (offset + sizeof(uint32_t) > model->mmap_file_.size()) {
                    throw std::runtime_error("Corrupted vocab header in .minf");
                }
                uint32_t len = 0;
                std::memcpy(&len, base + offset, sizeof(uint32_t));
                offset += sizeof(uint32_t);
                if (offset + len > model->mmap_file_.size()) {
                    throw std::runtime_error("Corrupted vocab token payload in .minf");
                }
                vocab.emplace_back(reinterpret_cast<const char*>(base + offset), len);
                offset += len;
            }
            model->tokenizer_.load_vocab(std::move(vocab));
            offset = align_up_64(offset);
        }

        const bool tie = (hdr.tie_word_embeddings != 0);
        const std::size_t needed_bytes = compute_total_fp32_floats(cfg, tie) * sizeof(float);
        if (offset + needed_bytes > model->mmap_file_.size()) {
            throw std::runtime_error("Truncated weight payload in .minf file: " + path);
        }

        const float* weights_ptr = reinterpret_cast<const float*>(base + offset);
        model->bind_fp32_pointers(weights_ptr, tie);
    } else {
        // v2: explicit tensor directory
        const std::size_t dir_bytes = static_cast<std::size_t>(hdr.tensor_count) * sizeof(MinfTensorEntry);
        if (sizeof(MinfHeader) + dir_bytes > model->mmap_file_.size()) {
            throw std::runtime_error("Truncated .minf v2 tensor directory: " + path);
        }
        const auto* entries = reinterpret_cast<const MinfTensorEntry*>(base + sizeof(MinfHeader));
        std::unordered_map<std::string, const MinfTensorEntry*> dir;
        dir.reserve(hdr.tensor_count);
        for (uint32_t i = 0; i < hdr.tensor_count; ++i) {
            const MinfTensorEntry& e = entries[i];
            if ((e.offset % 64) != 0 || e.offset > model->mmap_file_.size() || e.nbytes > model->mmap_file_.size() - e.offset) {
                throw std::runtime_error("Invalid tensor bounds/alignment in .minf v2: " + entry_name_str(e));
            }
            dir[entry_name_str(e)] = &e;
        }

        auto get_fp32 = [&](const std::string& name, std::size_t expected_floats, bool required = true) -> const float* {
            auto it = dir.find(name);
            if (it == dir.end()) {
                if (required) {
                    throw std::runtime_error("Missing required tensor in .minf v2: " + name);
                }
                return nullptr;
            }
            const MinfTensorEntry* e = it->second;
            if (e->dtype != static_cast<uint32_t>(MinfDType::FP32)) {
                throw std::runtime_error("Expected FP32 tensor for " + name);
            }
            if (e->nbytes != expected_floats * sizeof(float)) {
                throw std::runtime_error("Unexpected byte size for tensor " + name);
            }
            return reinterpret_cast<const float*>(base + e->offset);
        };

        auto get_q8_view = [&](const std::string& name, int32_t expected_out, int32_t expected_in) -> QuantizedMatrixQ8 {
            auto it = dir.find(name);
            if (it == dir.end()) {
                throw std::runtime_error("Missing required Q8_0 tensor in .minf v2: " + name);
            }
            const MinfTensorEntry* e = it->second;
            if (e->dtype != static_cast<uint32_t>(MinfDType::Q8_0)) {
                throw std::runtime_error("Expected Q8_0 tensor for " + name);
            }
            QuantizedMatrixQ8 qm;
            qm.out_dim = expected_out;
            qm.in_dim = expected_in;
            qm.padded_in_dim = ((expected_in + kQ8GroupSize - 1) / kQ8GroupSize) * kQ8GroupSize;
            qm.groups_per_row = qm.padded_in_dim / kQ8GroupSize;
            const std::size_t qs_bytes = static_cast<std::size_t>(expected_out) * qm.padded_in_dim;
            const std::size_t scales_off = align_up_64(qs_bytes);
            const std::size_t scales_bytes = static_cast<std::size_t>(expected_out) * qm.groups_per_row * sizeof(float);
            if (e->nbytes != scales_off + scales_bytes) {
                throw std::runtime_error("Unexpected Q8_0 byte size for tensor " + name);
            }
            qm.qs_view = reinterpret_cast<const int8_t*>(base + e->offset);
            qm.scales_view = reinterpret_cast<const float*>(base + e->offset + scales_off);
            return qm;
        };

        auto get_q4_view = [&](const std::string& name, int32_t expected_out, int32_t expected_in) -> QuantizedMatrixQ4 {
            auto it = dir.find(name);
            if (it == dir.end()) {
                throw std::runtime_error("Missing required Q4_0 tensor in .minf v2: " + name);
            }
            const MinfTensorEntry* e = it->second;
            if (e->dtype != static_cast<uint32_t>(MinfDType::Q4_0)) {
                throw std::runtime_error("Expected Q4_0 tensor for " + name);
            }
            QuantizedMatrixQ4 qm;
            qm.out_dim = expected_out;
            qm.in_dim = expected_in;
            qm.padded_in_dim = ((expected_in + kQ4GroupSize - 1) / kQ4GroupSize) * kQ4GroupSize;
            qm.groups_per_row = qm.padded_in_dim / kQ4GroupSize;
            const std::size_t qs_bytes = static_cast<std::size_t>(expected_out) * qm.row_qs_bytes();
            const std::size_t scales_off = align_up_64(qs_bytes);
            const std::size_t scales_bytes = static_cast<std::size_t>(expected_out) * qm.groups_per_row * sizeof(uint16_t);
            if (e->nbytes != scales_off + scales_bytes) {
                throw std::runtime_error("Unexpected Q4_0 byte size for tensor " + name);
            }
            qm.qs_view = base + e->offset;
            qm.scales_view = reinterpret_cast<const uint16_t*>(base + e->offset + scales_off);
            return qm;
        };

        const std::size_t dim = static_cast<std::size_t>(cfg.dim);
        const std::size_t kv_dim = static_cast<std::size_t>(cfg.kv_dim());
        const std::size_t hidden = static_cast<std::size_t>(cfg.hidden_dim);
        const std::size_t vocab = static_cast<std::size_t>(cfg.vocab_size);

        model->tie_embeddings_ = (hdr.tie_word_embeddings != 0);
        const bool is_q8_file = (hdr.quant_mode == static_cast<uint32_t>(QuantType::Q8_0));
        const bool is_q4_file = (hdr.quant_mode == static_cast<uint32_t>(QuantType::Q4_0));
        model->total_fp32_floats_ = compute_total_fp32_floats(cfg, model->tie_embeddings_);

        if (is_q4_file) {
            model->q4_only_ = true;
            model->has_q4_ = true;
            model->backend_ = BackendType::AVX2_Q4;

            auto emb_it = dir.find("model.embed_tokens.weight");
            if (emb_it == dir.end()) {
                throw std::runtime_error("Missing model.embed_tokens.weight in Q4_0 .minf v2");
            }
            if (emb_it->second->dtype == static_cast<uint32_t>(MinfDType::Q4_0)) {
                model->embed_is_q4_ = true;
                model->embed_tokens_q4_ = get_q4_view("model.embed_tokens.weight", cfg.vocab_size, cfg.dim);
            } else {
                model->embed_is_q4_ = false;
                model->embed_tokens_q8_ = get_q8_view("model.embed_tokens.weight", cfg.vocab_size, cfg.dim);
            }

            model->layers_fp32_.resize(cfg.n_layers);
            model->layers_q4_.resize(cfg.n_layers);
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                const std::string p = "model.layers." + std::to_string(l);
                auto& lw = model->layers_fp32_[l];
                auto& q4 = model->layers_q4_[l];
                lw.attn_norm = get_fp32(p + ".input_layernorm.weight", dim);
                lw.bq        = get_fp32(p + ".self_attn.q_proj.bias", dim, false);
                lw.bk        = get_fp32(p + ".self_attn.k_proj.bias", kv_dim, false);
                lw.bv        = get_fp32(p + ".self_attn.v_proj.bias", kv_dim, false);
                lw.ffn_norm  = get_fp32(p + ".post_attention_layernorm.weight", dim);

                q4.wq     = get_q4_view(p + ".self_attn.q_proj.weight", cfg.dim, cfg.dim);
                q4.wk     = get_q4_view(p + ".self_attn.k_proj.weight", cfg.kv_dim(), cfg.dim);
                q4.wv     = get_q4_view(p + ".self_attn.v_proj.weight", cfg.kv_dim(), cfg.dim);
                q4.wo     = get_q4_view(p + ".self_attn.o_proj.weight", cfg.dim, cfg.dim);
                q4.w_gate = get_q4_view(p + ".mlp.gate_proj.weight", cfg.hidden_dim, cfg.dim);
                q4.w_up   = get_q4_view(p + ".mlp.up_proj.weight", cfg.hidden_dim, cfg.dim);
                q4.w_down = get_q4_view(p + ".mlp.down_proj.weight", cfg.dim, cfg.hidden_dim);
            }

            model->final_norm_ = get_fp32("model.norm.weight", dim);
            if (model->tie_embeddings_) {
                model->lm_head_is_q4_ = model->embed_is_q4_;
                if (model->embed_is_q4_) {
                    model->lm_head_q4_.out_dim        = model->embed_tokens_q4_.out_dim;
                    model->lm_head_q4_.in_dim         = model->embed_tokens_q4_.in_dim;
                    model->lm_head_q4_.padded_in_dim  = model->embed_tokens_q4_.padded_in_dim;
                    model->lm_head_q4_.groups_per_row = model->embed_tokens_q4_.groups_per_row;
                    model->lm_head_q4_.qs_view        = model->embed_tokens_q4_.qs_view;
                    model->lm_head_q4_.scales_view    = model->embed_tokens_q4_.scales_view;
                } else {
                    model->lm_head_q8_.out_dim        = model->embed_tokens_q8_.out_dim;
                    model->lm_head_q8_.in_dim         = model->embed_tokens_q8_.in_dim;
                    model->lm_head_q8_.padded_in_dim  = model->embed_tokens_q8_.padded_in_dim;
                    model->lm_head_q8_.groups_per_row = model->embed_tokens_q8_.groups_per_row;
                    model->lm_head_q8_.qs_view        = model->embed_tokens_q8_.qs_view;
                    model->lm_head_q8_.scales_view    = model->embed_tokens_q8_.scales_view;
                }
            } else {
                auto lh_it = dir.find("lm_head.weight");
                if (lh_it == dir.end()) {
                    throw std::runtime_error("Missing lm_head.weight in Q4_0 .minf v2");
                }
                if (lh_it->second->dtype == static_cast<uint32_t>(MinfDType::Q4_0)) {
                    model->lm_head_is_q4_ = true;
                    model->lm_head_q4_ = get_q4_view("lm_head.weight", cfg.vocab_size, cfg.dim);
                } else {
                    model->lm_head_is_q4_ = false;
                    model->lm_head_q8_ = get_q8_view("lm_head.weight", cfg.vocab_size, cfg.dim);
                }
            }
        } else if (is_q8_file) {
            model->q8_only_ = true;
            model->has_q8_ = true;
            model->backend_ = BackendType::AVX2_INT8;
            model->embed_tokens_q8_ = get_q8_view("model.embed_tokens.weight", cfg.vocab_size, cfg.dim);

            model->layers_fp32_.resize(cfg.n_layers);
            model->layers_q8_.resize(cfg.n_layers);
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                const std::string p = "model.layers." + std::to_string(l);
                auto& lw = model->layers_fp32_[l];
                auto& q8 = model->layers_q8_[l];
                lw.attn_norm = get_fp32(p + ".input_layernorm.weight", dim);
                lw.bq        = get_fp32(p + ".self_attn.q_proj.bias", dim, false);
                lw.bk        = get_fp32(p + ".self_attn.k_proj.bias", kv_dim, false);
                lw.bv        = get_fp32(p + ".self_attn.v_proj.bias", kv_dim, false);
                lw.ffn_norm  = get_fp32(p + ".post_attention_layernorm.weight", dim);

                q8.wq     = get_q8_view(p + ".self_attn.q_proj.weight", cfg.dim, cfg.dim);
                q8.wk     = get_q8_view(p + ".self_attn.k_proj.weight", cfg.kv_dim(), cfg.dim);
                q8.wv     = get_q8_view(p + ".self_attn.v_proj.weight", cfg.kv_dim(), cfg.dim);
                q8.wo     = get_q8_view(p + ".self_attn.o_proj.weight", cfg.dim, cfg.dim);
                q8.w_gate = get_q8_view(p + ".mlp.gate_proj.weight", cfg.hidden_dim, cfg.dim);
                q8.w_up   = get_q8_view(p + ".mlp.up_proj.weight", cfg.hidden_dim, cfg.dim);
                q8.w_down = get_q8_view(p + ".mlp.down_proj.weight", cfg.dim, cfg.hidden_dim);
            }

            model->final_norm_ = get_fp32("model.norm.weight", dim);
            if (model->tie_embeddings_) {
                model->lm_head_q8_.out_dim        = model->embed_tokens_q8_.out_dim;
                model->lm_head_q8_.in_dim         = model->embed_tokens_q8_.in_dim;
                model->lm_head_q8_.padded_in_dim  = model->embed_tokens_q8_.padded_in_dim;
                model->lm_head_q8_.groups_per_row = model->embed_tokens_q8_.groups_per_row;
                model->lm_head_q8_.qs_view        = model->embed_tokens_q8_.qs_view;
                model->lm_head_q8_.scales_view    = model->embed_tokens_q8_.scales_view;
            } else {
                model->lm_head_q8_ = get_q8_view("lm_head.weight", cfg.vocab_size, cfg.dim);
            }
        } else {
            model->token_embedding_ = get_fp32("model.embed_tokens.weight", vocab * dim);
            std::size_t float_count = vocab * dim;

            model->layers_fp32_.resize(cfg.n_layers);
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                const std::string p = "model.layers." + std::to_string(l);
                auto& lw = model->layers_fp32_[l];
                lw.attn_norm = get_fp32(p + ".input_layernorm.weight", dim);
                lw.wq        = get_fp32(p + ".self_attn.q_proj.weight", dim * dim);
                lw.wk        = get_fp32(p + ".self_attn.k_proj.weight", kv_dim * dim);
                lw.wv        = get_fp32(p + ".self_attn.v_proj.weight", kv_dim * dim);
                lw.bq        = get_fp32(p + ".self_attn.q_proj.bias", dim, false);
                lw.bk        = get_fp32(p + ".self_attn.k_proj.bias", kv_dim, false);
                lw.bv        = get_fp32(p + ".self_attn.v_proj.bias", kv_dim, false);
                lw.wo        = get_fp32(p + ".self_attn.o_proj.weight", dim * dim);
                lw.ffn_norm  = get_fp32(p + ".post_attention_layernorm.weight", dim);
                lw.w_gate    = get_fp32(p + ".mlp.gate_proj.weight", hidden * dim);
                lw.w_up      = get_fp32(p + ".mlp.up_proj.weight", hidden * dim);
                lw.w_down    = get_fp32(p + ".mlp.down_proj.weight", dim * hidden);

                float_count += dim + dim * dim + 2 * kv_dim * dim + dim * dim + dim + 2 * hidden * dim + dim * hidden;
                if (lw.bq) float_count += dim;
                if (lw.bk) float_count += kv_dim;
                if (lw.bv) float_count += kv_dim;
            }

            model->final_norm_ = get_fp32("model.norm.weight", dim);
            float_count += dim;
            if (model->tie_embeddings_) {
                model->lm_head_ = model->token_embedding_;
            } else {
                model->lm_head_ = get_fp32("lm_head.weight", vocab * dim);
                float_count += vocab * dim;
            }
            model->total_fp32_floats_ = float_count;
        }

        // Load tokenizer.vocab, tokenizer.merges, and tokenizer.special_tokens blobs
        auto parse_str_list_blob = [&](const char* blob_name) -> std::vector<std::string> {
            std::vector<std::string> result;
            auto it = dir.find(blob_name);
            if (it == dir.end()) return result;
            const uint8_t* ptr = base + it->second->offset;
            const std::size_t sz = static_cast<std::size_t>(it->second->nbytes);
            if (sz < sizeof(uint32_t)) return result;
            uint32_t count = 0;
            std::memcpy(&count, ptr, sizeof(uint32_t));
            std::size_t off = sizeof(uint32_t);
            result.reserve(count);
            for (uint32_t i = 0; i < count && off + sizeof(uint32_t) <= sz; ++i) {
                uint32_t slen = 0;
                std::memcpy(&slen, ptr + off, sizeof(uint32_t));
                off += sizeof(uint32_t);
                if (off + slen > sz) break;
                result.emplace_back(reinterpret_cast<const char*>(ptr + off), slen);
                off += slen;
            }
            return result;
        };

        auto parse_special_tokens_json = [&]() -> std::vector<std::pair<std::string, int32_t>> {
            std::vector<std::pair<std::string, int32_t>> out;
            auto it = dir.find("tokenizer.special_tokens");
            if (it == dir.end()) return out;
            const char* p = reinterpret_cast<const char*>(base + it->second->offset);
            const std::size_t sz = static_cast<std::size_t>(it->second->nbytes);
            std::size_t i = 0;
            auto skip_ws = [&]() {
                while (i < sz && (p[i] == ' ' || p[i] == '\t' || p[i] == '\r' || p[i] == '\n')) ++i;
            };
            auto parse_json_str = [&](std::string& s) -> bool {
                skip_ws();
                if (i >= sz || p[i] != '"') return false;
                ++i;
                s.clear();
                while (i < sz && p[i] != '"') {
                    if (p[i] == '\\' && i + 1 < sz) {
                        ++i;
                        char esc = p[i++];
                        switch (esc) {
                            case '"': s.push_back('"'); break;
                            case '\\': s.push_back('\\'); break;
                            case '/': s.push_back('/'); break;
                            case 'b': s.push_back('\b'); break;
                            case 'f': s.push_back('\f'); break;
                            case 'n': s.push_back('\n'); break;
                            case 'r': s.push_back('\r'); break;
                            case 't': s.push_back('\t'); break;
                            case 'u':
                                if (i + 4 <= sz) {
                                    uint32_t cp = static_cast<uint32_t>(std::stoul(std::string(p + i, 4), nullptr, 16));
                                    i += 4;
                                    if (cp < 0x80) s.push_back(static_cast<char>(cp));
                                    else if (cp < 0x800) {
                                        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                                        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                                    } else {
                                        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                                        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                                        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                                    }
                                }
                                break;
                            default: s.push_back(esc); break;
                        }
                    } else {
                        s.push_back(p[i++]);
                    }
                }
                if (i >= sz || p[i] != '"') return false;
                ++i;
                return true;
            };
            skip_ws();
            if (i >= sz || p[i] != '{') return out;
            ++i;
            while (i < sz) {
                skip_ws();
                if (i < sz && p[i] == '}') break;
                if (i < sz && p[i] == ',') { ++i; continue; }
                std::string key;
                if (!parse_json_str(key)) break;
                skip_ws();
                if (i >= sz || p[i] != ':') break;
                ++i;
                skip_ws();
                bool neg = false;
                if (i < sz && p[i] == '-') { neg = true; ++i; }
                int64_t val = 0;
                while (i < sz && p[i] >= '0' && p[i] <= '9') {
                    val = val * 10 + (p[i++] - '0');
                }
                if (neg) val = -val;
                out.emplace_back(std::move(key), static_cast<int32_t>(val));
            }
            return out;
        };

        if ((hdr.flags & kMinfFlagLlama3Rope) != 0) {
            const float* rs_ptr = get_fp32("model.rope_scaling", 4, true);
            RopeScalingConfig rs;
            rs.enabled = true;
            rs.factor = rs_ptr[0];
            rs.low_freq_factor = rs_ptr[1];
            rs.high_freq_factor = rs_ptr[2];
            rs.original_max_position_embeddings = rs_ptr[3];
            model->set_rope_scaling(rs);
        }

        const TokenizerProfile tok_profile = ((hdr.flags & kMinfFlagLlama3Tokenizer) != 0)
            ? TokenizerProfile::LLAMA3
            : TokenizerProfile::QWEN2;

        std::vector<std::string> vocab_strs = parse_str_list_blob("tokenizer.vocab");
        std::vector<std::string> merge_strs = parse_str_list_blob("tokenizer.merges");
        std::vector<std::pair<std::string, int32_t>> special_toks = parse_special_tokens_json();
        if (static_cast<int32_t>(vocab_strs.size()) == cfg.vocab_size) {
            if (!merge_strs.empty()) {
                model->tokenizer_.load_bpe(
                    std::move(vocab_strs), std::move(merge_strs), std::move(special_toks), tok_profile);
            } else {
                model->tokenizer_.load_vocab(std::move(vocab_strs));
            }
        }
    }

    if (!model->q4_only_ && (build_int8 || backend == BackendType::AVX2_INT8)) {
        model->build_int8_weights();
    }
    if (backend == BackendType::AVX2_Q4 && !model->has_q4_) {
        model->build_q4_weights();
    }
    return model;
}

std::unique_ptr<LlamaModel> LlamaModel::create_synthetic(
    const ModelConfig& cfg,
    uint32_t seed,
    BackendType backend,
    bool build_int8) {
    auto model = std::unique_ptr<LlamaModel>(new LlamaModel(cfg, backend));
    const std::size_t total_floats = compute_total_fp32_floats(cfg, false);
    model->owned_fp32_weights_ = make_aligned_array<float>(total_floats);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    float* dst = model->owned_fp32_weights_.get();
    for (std::size_t i = 0; i < total_floats; ++i) {
        dst[i] = dist(rng);
    }

    model->bind_fp32_pointers(dst, false);
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        auto& lw = model->layers_fp32_[l];
        std::fill_n(const_cast<float*>(lw.attn_norm), cfg.dim, 1.0f);
        std::fill_n(const_cast<float*>(lw.ffn_norm), cfg.dim, 1.0f);
    }
    std::fill_n(const_cast<float*>(model->final_norm_), cfg.dim, 1.0f);

    if (build_int8 || backend == BackendType::AVX2_INT8) {
        model->build_int8_weights();
    }
    if (backend == BackendType::AVX2_Q4) {
        model->build_q4_weights();
    }
    return model;
}

void LlamaModel::build_int8_weights() {
    if (has_q8_) {
        return;
    }
    const int32_t dim = cfg_.dim;
    const int32_t kv_dim = cfg_.kv_dim();
    const int32_t hidden = cfg_.hidden_dim;

    layers_q8_.resize(cfg_.n_layers);
    for (int32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& fp = layers_fp32_[l];
        auto& q8 = layers_q8_[l];
        q8.wq     = quantize_fp32_to_q8_0(fp.wq,     dim,    dim);
        q8.wk     = quantize_fp32_to_q8_0(fp.wk,     kv_dim, dim);
        q8.wv     = quantize_fp32_to_q8_0(fp.wv,     kv_dim, dim);
        q8.wo     = quantize_fp32_to_q8_0(fp.wo,     dim,    dim);
        q8.w_gate = quantize_fp32_to_q8_0(fp.w_gate, hidden, dim);
        q8.w_up   = quantize_fp32_to_q8_0(fp.w_up,   hidden, dim);
        q8.w_down = quantize_fp32_to_q8_0(fp.w_down, dim,    hidden);
    }
    lm_head_q8_ = quantize_fp32_to_q8_0(lm_head_, cfg_.vocab_size, dim);
    has_q8_ = true;
}

void LlamaModel::build_q4_weights() {
    if (has_q4_) {
        return;
    }
    const int32_t dim = cfg_.dim;
    const int32_t kv_dim = cfg_.kv_dim();
    const int32_t hidden = cfg_.hidden_dim;

    layers_q4_.resize(cfg_.n_layers);
    for (int32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& fp = layers_fp32_[l];
        auto& q4 = layers_q4_[l];
        q4.wq     = quantize_fp32_to_q4_0(fp.wq,     dim,    dim);
        q4.wk     = quantize_fp32_to_q4_0(fp.wk,     kv_dim, dim);
        q4.wv     = quantize_fp32_to_q4_0(fp.wv,     kv_dim, dim);
        q4.wo     = quantize_fp32_to_q4_0(fp.wo,     dim,    dim);
        q4.w_gate = quantize_fp32_to_q4_0(fp.w_gate, hidden, dim);
        q4.w_up   = quantize_fp32_to_q4_0(fp.w_up,   hidden, dim);
        q4.w_down = quantize_fp32_to_q4_0(fp.w_down, dim,    hidden);
    }
    lm_head_q4_ = quantize_fp32_to_q4_0(lm_head_, cfg_.vocab_size, dim);
    lm_head_is_q4_ = true;
    has_q4_ = true;
}

void LlamaModel::set_backend(BackendType backend) {
    if (q8_only_ && backend != BackendType::AVX2_INT8) {
        throw std::runtime_error("Model loaded from Q8_0 .minf file only supports AVX2_INT8 backend");
    }
    if (q4_only_ && backend != BackendType::AVX2_Q4) {
        throw std::runtime_error("Model loaded from Q4_0 .minf file only supports AVX2_Q4 backend");
    }
    if (backend == BackendType::AVX2_INT8 && !has_q8_) {
        build_int8_weights();
    }
    if (backend == BackendType::AVX2_Q4 && !has_q4_) {
        build_q4_weights();
    }
    backend_ = backend;
}

void LlamaModel::linear_vec(
    float* y,
    const float* w_fp32,
    const QuantizedMatrixQ8* w_q8,
    const float* x,
    int32_t out_dim,
    int32_t in_dim,
    const QuantizedMatrixQ4* w_q4) {
    switch (backend_) {
        case BackendType::NAIVE_FP32:
            gemv_fp32_naive(y, w_fp32, x, out_dim, in_dim);
            break;
        case BackendType::AVX2_FP32:
            gemv_fp32_avx2(y, w_fp32, x, out_dim, in_dim);
            break;
        case BackendType::AVX2_INT8:
            gemv_q8_0_avx2(y, *w_q8, x, &arena_);
            break;
        case BackendType::AVX2_Q4:
            gemv_q4_0_avx2(y, *w_q4, x, &arena_);
            break;
    }
}

void LlamaModel::linear_mat(
    float* C,
    const float* A,
    const float* w_fp32,
    const QuantizedMatrixQ8* w_q8,
    int32_t M,
    int32_t N,
    int32_t K,
    const QuantizedMatrixQ4* w_q4) {
    switch (backend_) {
        case BackendType::NAIVE_FP32:
            gemm_fp32_naive(C, A, w_fp32, M, N, K);
            break;
        case BackendType::AVX2_FP32:
            gemm_fp32_avx2(C, A, w_fp32, M, N, K);
            break;
        case BackendType::AVX2_INT8:
            gemm_q8_0_avx2(C, A, *w_q8, M, &arena_);
            break;
        case BackendType::AVX2_Q4:
            gemm_q4_0_avx2(C, A, *w_q4, M, &arena_);
            break;
    }
}

bool LlamaModel::forward_token(
    int32_t seq_id,
    int32_t token,
    int32_t pos,
    PagedKVCacheManager& kv_cache,
    float* logits_out) {
    if (token < 0 || token >= cfg_.vocab_size || pos < 0 || pos >= cfg_.max_seq_len) {
        return false;
    }
    int32_t phys_blk = -1;
    int32_t offset = 0;
    if (!kv_cache.append_token_slot(seq_id, phys_blk, offset)) {
        return false;
    }

    arena_.reset();
    const int32_t dim = cfg_.dim;
    const int32_t kv_dim = cfg_.kv_dim();
    const int32_t hidden = cfg_.hidden_dim;
    const int32_t half_dim = cfg_.head_dim() / 2;
    const bool use_avx2 = (backend_ != BackendType::NAIVE_FP32);

    const float* cos_row = rope_cos_.data() + static_cast<std::size_t>(pos) * half_dim;
    const float* sin_row = rope_sin_.data() + static_cast<std::size_t>(pos) * half_dim;

    float* x        = arena_.alloc_aligned<float>(dim);
    float* xb       = arena_.alloc_aligned<float>(dim);
    float* q        = arena_.alloc_aligned<float>(dim);
    float* k        = arena_.alloc_aligned<float>(kv_dim);
    float* v        = arena_.alloc_aligned<float>(kv_dim);
    float* attn_out = arena_.alloc_aligned<float>(dim);
    float* hb       = arena_.alloc_aligned<float>(hidden);
    float* hb2      = arena_.alloc_aligned<float>(hidden);

    if (token_embedding_) {
        std::memcpy(x, token_embedding_ + static_cast<std::size_t>(token) * dim,
                    static_cast<std::size_t>(dim) * sizeof(float));
    } else if (embed_is_q4_) {
        dequantize_row_q4_0(x, embed_tokens_q4_, token);
    } else {
        dequantize_row_q8_0(x, embed_tokens_q8_, token);
    }

    for (int32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& fp = layers_fp32_[l];
        const auto* q8 = has_q8_ ? &layers_q8_[l] : nullptr;
        const auto* q4 = has_q4_ ? &layers_q4_[l] : nullptr;

        if (use_avx2) {
            rmsnorm_avx2(xb, x, fp.attn_norm, dim, cfg_.rms_norm_eps);
        } else {
            rmsnorm_naive(xb, x, fp.attn_norm, dim, cfg_.rms_norm_eps);
        }

        if (backend_ == BackendType::AVX2_Q4) {
            gemv_q4_0_qkv_avx2(q, k, v, q4->wq, q4->wk, q4->wv, fp.bq, fp.bk, fp.bv, xb, &arena_);
        } else if (backend_ == BackendType::AVX2_INT8) {
            gemv_q8_0_qkv_avx2(q, k, v, q8->wq, q8->wk, q8->wv, fp.bq, fp.bk, fp.bv, xb, &arena_);
        } else if (backend_ == BackendType::AVX2_FP32) {
            gemv_fp32_qkv_avx2(q, k, v, fp.wq, fp.wk, fp.wv, fp.bq, fp.bk, fp.bv, xb, dim, kv_dim);
        } else {
            linear_vec(q, fp.wq, nullptr, xb, dim, dim);
            linear_vec(k, fp.wk, nullptr, xb, kv_dim, dim);
            linear_vec(v, fp.wv, nullptr, xb, kv_dim, dim);
            if (fp.bq) vec_add_inplace(q, fp.bq, dim);
            if (fp.bk) vec_add_inplace(k, fp.bk, kv_dim);
            if (fp.bv) vec_add_inplace(v, fp.bv, kv_dim);
        }

        rope_apply_cached(q, k, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim(), cos_row, sin_row);

        kv_cache.write_kv(l, phys_blk, offset, k, v);
        kv_cache.paged_attention_decode(seq_id, l, q, attn_out, use_avx2, &arena_);

        linear_vec(xb, fp.wo, q8 ? &q8->wo : nullptr, attn_out, dim, dim, q4 ? &q4->wo : nullptr);
        vec_add_inplace(x, xb, dim);

        if (use_avx2) {
            rmsnorm_avx2(xb, x, fp.ffn_norm, dim, cfg_.rms_norm_eps);
        } else {
            rmsnorm_naive(xb, x, fp.ffn_norm, dim, cfg_.rms_norm_eps);
        }

        if (backend_ == BackendType::AVX2_Q4) {
            gemv_q4_0_gate_up_swiglu_avx2(hb, q4->w_gate, q4->w_up, xb, &arena_);
        } else if (backend_ == BackendType::AVX2_INT8) {
            gemv_q8_0_gate_up_swiglu_avx2(hb, q8->w_gate, q8->w_up, xb, &arena_);
        } else if (backend_ == BackendType::AVX2_FP32) {
            gemv_fp32_gate_up_swiglu_avx2(hb, fp.w_gate, fp.w_up, xb, hidden, dim);
        } else {
            linear_vec(hb,  fp.w_gate, nullptr, xb, hidden, dim);
            linear_vec(hb2, fp.w_up,   nullptr, xb, hidden, dim);
            swiglu_naive(hb, hb, hb2, hidden);
        }

        linear_vec(xb, fp.w_down, q8 ? &q8->w_down : nullptr, hb, dim, hidden, q4 ? &q4->w_down : nullptr);
        vec_add_inplace(x, xb, dim);
    }

    if (use_avx2) {
        rmsnorm_avx2(xb, x, final_norm_, dim, cfg_.rms_norm_eps);
    } else {
        rmsnorm_naive(xb, x, final_norm_, dim, cfg_.rms_norm_eps);
    }

    if (backend_ == BackendType::AVX2_Q4 && !lm_head_is_q4_) {
        gemv_q8_0_avx2(logits_out, lm_head_q8_, xb, &arena_);
    } else {
        linear_vec(logits_out, lm_head_, has_q8_ ? &lm_head_q8_ : nullptr, xb, cfg_.vocab_size, dim,
                   (has_q4_ && lm_head_is_q4_) ? &lm_head_q4_ : nullptr);
    }
    if (kv_cache.prefix_caching_enabled()) {
        kv_cache.commit_tokens_for_apc(seq_id, &token, 1);
    }
    return true;
}

bool LlamaModel::forward_batch_decode(
    const std::vector<int32_t>& seq_ids,
    const std::vector<int32_t>& tokens,
    const std::vector<int32_t>& positions,
    PagedKVCacheManager& kv_cache,
    float* logits_out) {
    const int32_t B = static_cast<int32_t>(seq_ids.size());
    if (B == 0) {
        return true;
    }
    if (static_cast<int32_t>(tokens.size()) != B || static_cast<int32_t>(positions.size()) != B) {
        return false;
    }
    if (B == 1) {
        return forward_token(seq_ids[0], tokens[0], positions[0], kv_cache, logits_out);
    }

    for (int32_t b = 0; b < B; ++b) {
        if (tokens[b] < 0 || tokens[b] >= cfg_.vocab_size ||
            positions[b] < 0 || positions[b] >= cfg_.max_seq_len) {
            return false;
        }
    }

    // Grow arena lazily only if batch ever exceeds initialized capacity (steady-state B <= 256 stays zero-alloc).
    if (B > kPrefillChunkSize) {
        init_arena(B);
    }

    int32_t stack_blks[64];
    int32_t stack_offs[64];
    std::vector<int32_t> heap_blks;
    std::vector<int32_t> heap_offs;
    int32_t* slot_blks = stack_blks;
    int32_t* slot_offs = stack_offs;
    if (B > 64) {
        heap_blks.resize(B);
        heap_offs.resize(B);
        slot_blks = heap_blks.data();
        slot_offs = heap_offs.data();
    }

    for (int32_t b = 0; b < B; ++b) {
        if (!kv_cache.append_token_slot(seq_ids[b], slot_blks[b], slot_offs[b])) {
            return false;
        }
    }

    arena_.reset();
    const int32_t dim = cfg_.dim;
    const int32_t kv_dim = cfg_.kv_dim();
    const int32_t hidden = cfg_.hidden_dim;
    const int32_t half_dim = cfg_.head_dim() / 2;
    const bool use_avx2 = (backend_ != BackendType::NAIVE_FP32);

    float* X       = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * dim);
    float* XB      = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * dim);
    float* Q       = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * dim);
    float* K       = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * kv_dim);
    float* V       = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * kv_dim);
    float* AttnOut = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * dim);
    float* HB      = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * hidden);
    float* HB2     = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * hidden);

    int8_t*  xq_buf = nullptr;
    float*   xs_buf = nullptr;
    int16_t* xu_buf = nullptr;
    if (backend_ == BackendType::AVX2_INT8 && has_q8_) {
        const int32_t padded_dim = layers_q8_[0].wq.padded_in_dim;
        xq_buf = arena_.alloc_aligned<int8_t>(static_cast<std::size_t>(B) * padded_dim);
        xs_buf = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * (padded_dim / kQ8GroupSize));
        xu_buf = arena_.alloc_aligned<int16_t>(static_cast<std::size_t>(B) * (padded_dim / kQ8GroupSize));
    } else if (backend_ == BackendType::AVX2_Q4 && has_q4_) {
        const int32_t padded_dim = layers_q4_[0].wq.padded_in_dim;
        xq_buf = arena_.alloc_aligned<int8_t>(static_cast<std::size_t>(B) * padded_dim);
        xs_buf = arena_.alloc_aligned<float>(static_cast<std::size_t>(B) * (padded_dim / kQ4GroupSize));
        xu_buf = arena_.alloc_aligned<int16_t>(static_cast<std::size_t>(B) * (padded_dim / kQ4GroupSize));
    }

    for (int32_t b = 0; b < B; ++b) {
        if (token_embedding_) {
            std::memcpy(
                X + static_cast<std::size_t>(b) * dim,
                token_embedding_ + static_cast<std::size_t>(tokens[b]) * dim,
                static_cast<std::size_t>(dim) * sizeof(float));
        } else if (embed_is_q4_) {
            dequantize_row_q4_0(X + static_cast<std::size_t>(b) * dim, embed_tokens_q4_, tokens[b]);
        } else {
            dequantize_row_q8_0(X + static_cast<std::size_t>(b) * dim, embed_tokens_q8_, tokens[b]);
        }
    }

    for (int32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& fp = layers_fp32_[l];
        const auto* q8 = has_q8_ ? &layers_q8_[l] : nullptr;
        const auto* q4 = has_q4_ ? &layers_q4_[l] : nullptr;

        for (int32_t b = 0; b < B; ++b) {
            float* xb_row = XB + static_cast<std::size_t>(b) * dim;
            const float* x_row = X + static_cast<std::size_t>(b) * dim;
            if (use_avx2) {
                rmsnorm_avx2(xb_row, x_row, fp.attn_norm, dim, cfg_.rms_norm_eps);
            } else {
                rmsnorm_naive(xb_row, x_row, fp.attn_norm, dim, cfg_.rms_norm_eps);
            }
        }

        if (backend_ == BackendType::AVX2_Q4) {
            quantize_rows_q8_0_with_sums_avx2(XB, B, dim, q4->wq.padded_in_dim, xq_buf, xs_buf, xu_buf);
            gemm_q4_0_qkv_prequant_avx2(Q, K, V, xq_buf, xs_buf, xu_buf, q4->wq, q4->wk, q4->wv, B);
        } else if (backend_ == BackendType::AVX2_INT8) {
            quantize_rows_q8_0_with_sums_avx2(XB, B, dim, q8->wq.padded_in_dim, xq_buf, xs_buf, xu_buf);
            gemm_q8_0_qkv_prequant_avx2(Q, K, V, xq_buf, xs_buf, q8->wq, q8->wk, q8->wv, B, xu_buf);
        } else {
            linear_mat(Q, XB, fp.wq, nullptr, B, dim, dim);
            linear_mat(K, XB, fp.wk, nullptr, B, kv_dim, dim);
            linear_mat(V, XB, fp.wv, nullptr, B, kv_dim, dim);
        }

        for (int32_t b = 0; b < B; ++b) {
            float* qb = Q + static_cast<std::size_t>(b) * dim;
            float* kb = K + static_cast<std::size_t>(b) * kv_dim;
            float* vb = V + static_cast<std::size_t>(b) * kv_dim;
            if (fp.bq) vec_add_inplace(qb, fp.bq, dim);
            if (fp.bk) vec_add_inplace(kb, fp.bk, kv_dim);
            if (fp.bv) vec_add_inplace(vb, fp.bv, kv_dim);

            const float* cos_row = rope_cos_.data() + static_cast<std::size_t>(positions[b]) * half_dim;
            const float* sin_row = rope_sin_.data() + static_cast<std::size_t>(positions[b]) * half_dim;
            rope_apply_cached(qb, kb, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim(), cos_row, sin_row);
            kv_cache.write_kv(l, slot_blks[b], slot_offs[b], kb, vb);
        }

        kv_cache.paged_attention_batch_decode(seq_ids, l, Q, AttnOut, use_avx2, &arena_);

        linear_mat(XB, AttnOut, fp.wo, q8 ? &q8->wo : nullptr, B, dim, dim, q4 ? &q4->wo : nullptr);
        vec_add_inplace(X, XB, B * dim);

        for (int32_t b = 0; b < B; ++b) {
            float* xb_row = XB + static_cast<std::size_t>(b) * dim;
            const float* x_row = X + static_cast<std::size_t>(b) * dim;
            if (use_avx2) {
                rmsnorm_avx2(xb_row, x_row, fp.ffn_norm, dim, cfg_.rms_norm_eps);
            } else {
                rmsnorm_naive(xb_row, x_row, fp.ffn_norm, dim, cfg_.rms_norm_eps);
            }
        }

        if (backend_ == BackendType::AVX2_Q4) {
            quantize_rows_q8_0_with_sums_avx2(XB, B, dim, q4->w_gate.padded_in_dim, xq_buf, xs_buf, xu_buf);
            gemm_q4_0_gate_up_swiglu_prequant_avx2(HB, xq_buf, xs_buf, xu_buf, q4->w_gate, q4->w_up, B);
        } else if (backend_ == BackendType::AVX2_INT8) {
            quantize_rows_q8_0_with_sums_avx2(XB, B, dim, q8->w_gate.padded_in_dim, xq_buf, xs_buf, xu_buf);
            gemm_q8_0_gate_up_swiglu_prequant_avx2(HB, xq_buf, xs_buf, q8->w_gate, q8->w_up, B, xu_buf);
        } else {
            linear_mat(HB,  XB, fp.w_gate, nullptr, B, hidden, dim);
            linear_mat(HB2, XB, fp.w_up,   nullptr, B, hidden, dim);
            if (use_avx2) {
                swiglu_avx2(HB, HB, HB2, B * hidden);
            } else {
                swiglu_naive(HB, HB, HB2, B * hidden);
            }
        }

        linear_mat(XB, HB, fp.w_down, q8 ? &q8->w_down : nullptr, B, dim, hidden, q4 ? &q4->w_down : nullptr);
        vec_add_inplace(X, XB, B * dim);
    }

    for (int32_t b = 0; b < B; ++b) {
        float* xb_row = XB + static_cast<std::size_t>(b) * dim;
        const float* x_row = X + static_cast<std::size_t>(b) * dim;
        if (use_avx2) {
            rmsnorm_avx2(xb_row, x_row, final_norm_, dim, cfg_.rms_norm_eps);
        } else {
            rmsnorm_naive(xb_row, x_row, final_norm_, dim, cfg_.rms_norm_eps);
        }
    }

    if (backend_ == BackendType::AVX2_Q4 && !lm_head_is_q4_) {
        gemm_q8_0_avx2(logits_out, XB, lm_head_q8_, B, &arena_);
    } else {
        linear_mat(logits_out, XB, lm_head_, has_q8_ ? &lm_head_q8_ : nullptr, B, cfg_.vocab_size, dim,
                   (has_q4_ && lm_head_is_q4_) ? &lm_head_q4_ : nullptr);
    }
    if (kv_cache.prefix_caching_enabled()) {
        for (int32_t b = 0; b < B; ++b) {
            kv_cache.commit_tokens_for_apc(seq_ids[b], &tokens[b], 1);
        }
    }
    return true;
}

bool LlamaModel::forward_prefill(
    int32_t seq_id,
    const std::vector<int32_t>& tokens,
    int32_t start_pos,
    PagedKVCacheManager& kv_cache,
    float* logits_out,
    const std::string& dump_dir) {
    if (tokens.empty()) {
        return false;
    }
    const bool do_dump = !dump_dir.empty();
    if (tokens.size() == 1 && !do_dump) {
        return forward_token(seq_id, tokens[0], start_pos, kv_cache, logits_out);
    }

    const int32_t total = static_cast<int32_t>(tokens.size());
    if (start_pos < 0 || start_pos + total > cfg_.max_seq_len) {
        return false;
    }
    if (do_dump) {
        std::filesystem::create_directories(dump_dir);
    }

    return forward_prefill_slice(
        seq_id,
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        start_pos,
        kv_cache,
        logits_out,
        true);
}

bool LlamaModel::forward_prefill_slice(
    int32_t seq_id,
    const int32_t* tokens,
    int32_t num_tokens,
    int32_t start_pos,
    PagedKVCacheManager& kv_cache,
    float* logits_out,
    bool compute_logits) {
    if (!tokens || num_tokens <= 0) {
        return false;
    }
    if (num_tokens == 1 && compute_logits) {
        return forward_token(seq_id, tokens[0], start_pos, kv_cache, logits_out);
    }
    if (start_pos < 0 || start_pos + num_tokens > cfg_.max_seq_len) {
        return false;
    }

    int32_t processed = 0;
    while (processed < num_tokens) {
        const int32_t chunk_len = std::min<int32_t>(kPrefillChunkSize, num_tokens - processed);
        const bool is_last = (processed + chunk_len == num_tokens);
        if (!forward_prefill_chunk(
                seq_id,
                tokens + processed,
                chunk_len,
                start_pos + processed,
                kv_cache,
                logits_out,
                compute_logits && is_last,
                "",
                false)) {
            return false;
        }
        processed += chunk_len;
    }
    return true;
}

bool LlamaModel::forward_prefill_chunk(
    int32_t seq_id,
    const int32_t* tokens,
    int32_t M,
    int32_t start_pos,
    PagedKVCacheManager& kv_cache,
    float* logits_out,
    bool compute_logits,
    const std::string& dump_dir,
    bool append_dump) {
    if (M <= 0) {
        return false;
    }
    const bool do_dump = !dump_dir.empty();

    int32_t stack_blks[kPrefillChunkSize];
    int32_t stack_offs[kPrefillChunkSize];
    std::vector<int32_t> heap_blks;
    std::vector<int32_t> heap_offs;
    int32_t* slot_blks = stack_blks;
    int32_t* slot_offs = stack_offs;
    if (M > kPrefillChunkSize) {
        heap_blks.resize(M);
        heap_offs.resize(M);
        slot_blks = heap_blks.data();
        slot_offs = heap_offs.data();
    }
    for (int32_t m = 0; m < M; ++m) {
        if (tokens[m] < 0 || tokens[m] >= cfg_.vocab_size) {
            return false;
        }
        if (!kv_cache.append_token_slot(seq_id, slot_blks[m], slot_offs[m])) {
            return false;
        }
    }

    arena_.reset();
    const int32_t dim = cfg_.dim;
    const int32_t kv_dim = cfg_.kv_dim();
    const int32_t hidden = cfg_.hidden_dim;
    const int32_t half_dim = cfg_.head_dim() / 2;
    const bool use_avx2 = (backend_ != BackendType::NAIVE_FP32);

    float* X        = arena_.alloc_aligned<float>(static_cast<std::size_t>(M) * dim);
    float* XB       = arena_.alloc_aligned<float>(static_cast<std::size_t>(M) * dim);
    float* Q        = arena_.alloc_aligned<float>(static_cast<std::size_t>(M) * dim);
    float* K        = arena_.alloc_aligned<float>(static_cast<std::size_t>(M) * kv_dim);
    float* V        = arena_.alloc_aligned<float>(static_cast<std::size_t>(M) * kv_dim);
    float* AttnOut  = arena_.alloc_aligned<float>(static_cast<std::size_t>(M) * dim);
    float* HB       = arena_.alloc_aligned<float>(static_cast<std::size_t>(M) * hidden);
    float* HB2      = arena_.alloc_aligned<float>(static_cast<std::size_t>(M) * hidden);

    for (int32_t m = 0; m < M; ++m) {
        if (token_embedding_) {
            std::memcpy(
                X + static_cast<std::size_t>(m) * dim,
                token_embedding_ + static_cast<std::size_t>(tokens[m]) * dim,
                static_cast<std::size_t>(dim) * sizeof(float));
        } else if (embed_is_q4_) {
            dequantize_row_q4_0(X + static_cast<std::size_t>(m) * dim, embed_tokens_q4_, tokens[m]);
        } else {
            dequantize_row_q8_0(X + static_cast<std::size_t>(m) * dim, embed_tokens_q8_, tokens[m]);
        }
    }

    if (do_dump) {
        write_bin_file(dump_dir + "/embedding.bin", X, static_cast<std::size_t>(M) * dim, append_dump);
    }

    for (int32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& fp = layers_fp32_[l];
        const auto* q8 = has_q8_ ? &layers_q8_[l] : nullptr;
        const auto* q4 = has_q4_ ? &layers_q4_[l] : nullptr;

        for (int32_t m = 0; m < M; ++m) {
            float* xm = X + static_cast<std::size_t>(m) * dim;
            float* xbm = XB + static_cast<std::size_t>(m) * dim;
            if (use_avx2) {
                rmsnorm_avx2(xbm, xm, fp.attn_norm, dim, cfg_.rms_norm_eps);
            } else {
                rmsnorm_naive(xbm, xm, fp.attn_norm, dim, cfg_.rms_norm_eps);
            }
        }

        linear_mat(Q, XB, fp.wq, q8 ? &q8->wq : nullptr, M, dim, dim, q4 ? &q4->wq : nullptr);
        linear_mat(K, XB, fp.wk, q8 ? &q8->wk : nullptr, M, kv_dim, dim, q4 ? &q4->wk : nullptr);
        linear_mat(V, XB, fp.wv, q8 ? &q8->wv : nullptr, M, kv_dim, dim, q4 ? &q4->wv : nullptr);

        for (int32_t m = 0; m < M; ++m) {
            float* qm = Q + static_cast<std::size_t>(m) * dim;
            float* km = K + static_cast<std::size_t>(m) * kv_dim;
            float* vm = V + static_cast<std::size_t>(m) * kv_dim;

            if (fp.bq) vec_add_inplace(qm, fp.bq, dim);
            if (fp.bk) vec_add_inplace(km, fp.bk, kv_dim);
            if (fp.bv) vec_add_inplace(vm, fp.bv, kv_dim);

            const float* cos_row = rope_cos_.data() + static_cast<std::size_t>(start_pos + m) * half_dim;
            const float* sin_row = rope_sin_.data() + static_cast<std::size_t>(start_pos + m) * half_dim;
            rope_apply_cached(qm, km, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim(), cos_row, sin_row);
            kv_cache.write_kv(l, slot_blks[m], slot_offs[m], km, vm);
        }

        for (int32_t m = 0; m < M; ++m) {
            const float* qm = Q + static_cast<std::size_t>(m) * dim;
            float* am = AttnOut + static_cast<std::size_t>(m) * dim;
            kv_cache.paged_attention_decode(seq_id, l, qm, am, use_avx2, &arena_, start_pos + m + 1);
        }

        linear_mat(XB, AttnOut, fp.wo, q8 ? &q8->wo : nullptr, M, dim, dim, q4 ? &q4->wo : nullptr);
        vec_add_inplace(X, XB, M * dim);

        for (int32_t m = 0; m < M; ++m) {
            float* xm = X + static_cast<std::size_t>(m) * dim;
            float* xbm = XB + static_cast<std::size_t>(m) * dim;
            if (use_avx2) {
                rmsnorm_avx2(xbm, xm, fp.ffn_norm, dim, cfg_.rms_norm_eps);
            } else {
                rmsnorm_naive(xbm, xm, fp.ffn_norm, dim, cfg_.rms_norm_eps);
            }
        }

        linear_mat(HB,  XB, fp.w_gate, q8 ? &q8->w_gate : nullptr, M, hidden, dim, q4 ? &q4->w_gate : nullptr);
        linear_mat(HB2, XB, fp.w_up,   q8 ? &q8->w_up   : nullptr, M, hidden, dim, q4 ? &q4->w_up   : nullptr);

        if (use_avx2) {
            swiglu_avx2(HB, HB, HB2, M * hidden);
        } else {
            swiglu_naive(HB, HB, HB2, M * hidden);
        }

        linear_mat(XB, HB, fp.w_down, q8 ? &q8->w_down : nullptr, M, dim, hidden, q4 ? &q4->w_down : nullptr);
        vec_add_inplace(X, XB, M * dim);

        if (do_dump) {
            char name_buf[32];
            std::snprintf(name_buf, sizeof(name_buf), "/layer_%02d.bin", l);
            write_bin_file(dump_dir + name_buf, X, static_cast<std::size_t>(M) * dim, append_dump);
        }
    }

    if (do_dump) {
        for (int32_t m = 0; m < M; ++m) {
            float* xm = X + static_cast<std::size_t>(m) * dim;
            float* xbm = XB + static_cast<std::size_t>(m) * dim;
            if (use_avx2) {
                rmsnorm_avx2(xbm, xm, final_norm_, dim, cfg_.rms_norm_eps);
            } else {
                rmsnorm_naive(xbm, xm, final_norm_, dim, cfg_.rms_norm_eps);
            }
        }
        write_bin_file(dump_dir + "/final_norm.bin", XB, static_cast<std::size_t>(M) * dim, append_dump);
        if (compute_logits && logits_out) {
            const float* last_xb = XB + static_cast<std::size_t>(M - 1) * dim;
            if (backend_ == BackendType::AVX2_Q4 && !lm_head_is_q4_) {
                gemv_q8_0_avx2(logits_out, lm_head_q8_, last_xb, &arena_);
            } else {
                linear_vec(logits_out, lm_head_, has_q8_ ? &lm_head_q8_ : nullptr, last_xb, cfg_.vocab_size, dim,
                           (has_q4_ && lm_head_is_q4_) ? &lm_head_q4_ : nullptr);
            }
            write_bin_file(dump_dir + "/logits.bin", logits_out, static_cast<std::size_t>(cfg_.vocab_size), false);
        }
        if (kv_cache.prefix_caching_enabled()) {
            kv_cache.commit_tokens_for_apc(seq_id, tokens, M);
        }
        return true;
    }

    if (compute_logits && logits_out) {
        const float* last_x = X + static_cast<std::size_t>(M - 1) * dim;
        float* last_xb = XB;
        if (use_avx2) {
            rmsnorm_avx2(last_xb, last_x, final_norm_, dim, cfg_.rms_norm_eps);
        } else {
            rmsnorm_naive(last_xb, last_x, final_norm_, dim, cfg_.rms_norm_eps);
        }
        if (backend_ == BackendType::AVX2_Q4 && !lm_head_is_q4_) {
            gemv_q8_0_avx2(logits_out, lm_head_q8_, last_xb, &arena_);
        } else {
            linear_vec(logits_out, lm_head_, has_q8_ ? &lm_head_q8_ : nullptr, last_xb, cfg_.vocab_size, dim,
                       (has_q4_ && lm_head_is_q4_) ? &lm_head_q4_ : nullptr);
        }
    }
    if (kv_cache.prefix_caching_enabled()) {
        kv_cache.commit_tokens_for_apc(seq_id, tokens, M);
    }
    return true;
}

std::size_t LlamaModel::weight_fp32_bytes() const noexcept {
    return total_fp32_floats_ * sizeof(float);
}

std::size_t LlamaModel::weight_int8_bytes() const noexcept {
    if (!has_q8_) {
        return 0;
    }
    std::size_t bytes = q8_only_
        ? embed_tokens_q8_.memory_bytes()
        : static_cast<std::size_t>(cfg_.vocab_size) * cfg_.dim * sizeof(float);
    for (int32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& q8 = layers_q8_[l];
        const auto& fp = layers_fp32_[l];
        bytes += q8.wq.memory_bytes() + q8.wk.memory_bytes() + q8.wv.memory_bytes() + q8.wo.memory_bytes();
        bytes += q8.w_gate.memory_bytes() + q8.w_up.memory_bytes() + q8.w_down.memory_bytes();
        bytes += static_cast<std::size_t>(cfg_.dim) * 2 * sizeof(float);
        if (fp.bq) bytes += static_cast<std::size_t>(cfg_.dim) * sizeof(float);
        if (fp.bk) bytes += static_cast<std::size_t>(cfg_.kv_dim()) * sizeof(float);
        if (fp.bv) bytes += static_cast<std::size_t>(cfg_.kv_dim()) * sizeof(float);
    }
    bytes += static_cast<std::size_t>(cfg_.dim) * sizeof(float);
    if (!q8_only_ || !tie_embeddings_) {
        bytes += lm_head_q8_.memory_bytes();
    }
    return bytes;
}

std::size_t LlamaModel::weight_q4_bytes() const noexcept {
    if (!has_q4_) {
        return 0;
    }
    std::size_t bytes = 0;
    if (q4_only_) {
        bytes += embed_is_q4_ ? embed_tokens_q4_.memory_bytes() : embed_tokens_q8_.memory_bytes();
    } else {
        bytes += static_cast<std::size_t>(cfg_.vocab_size) * cfg_.dim * sizeof(float);
    }
    for (int32_t l = 0; l < cfg_.n_layers; ++l) {
        const auto& q4 = layers_q4_[l];
        const auto& fp = layers_fp32_[l];
        bytes += q4.wq.memory_bytes() + q4.wk.memory_bytes() + q4.wv.memory_bytes() + q4.wo.memory_bytes();
        bytes += q4.w_gate.memory_bytes() + q4.w_up.memory_bytes() + q4.w_down.memory_bytes();
        bytes += static_cast<std::size_t>(cfg_.dim) * 2 * sizeof(float);
        if (fp.bq) bytes += static_cast<std::size_t>(cfg_.dim) * sizeof(float);
        if (fp.bk) bytes += static_cast<std::size_t>(cfg_.kv_dim()) * sizeof(float);
        if (fp.bv) bytes += static_cast<std::size_t>(cfg_.kv_dim()) * sizeof(float);
    }
    bytes += static_cast<std::size_t>(cfg_.dim) * sizeof(float);
    if (!q4_only_ || !tie_embeddings_) {
        bytes += lm_head_is_q4_ ? lm_head_q4_.memory_bytes() : lm_head_q8_.memory_bytes();
    }
    return bytes;
}

} // namespace mini_infer
