#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace mini_infer;

namespace {

void print_usage() {
    std::cout << "mini-infer CLI (C++20 LLM Inference Engine)\n"
              << "Usage: mini_infer_cli --model <path.minf> [options]\n"
              << "Options:\n"
              << "  --model <path>        Path to .minf model weights (required)\n"
              << "  --inspect             Validate .minf v2 tensor directory & CRC32 checksums\n"
              << "  --dump <dir>          Dump prefill hidden states & logits + greedy_tokens.json\n"
              << "  --prompt <text>       Input prompt string\n"
              << "  --tokens <ids>        Comma-separated token IDs (e.g. 1,2,3,4)\n"
              << "  --backend <mode>      naive | avx2 | int8 (default: avx2)\n"
              << "  --max-tokens <N>      Max tokens to generate (default: 16)\n"
              << "  --temp <float>        Sampling temperature (default: 0.0 greedy)\n"
              << "  --top-k <int>         Top-k sampling (default: 40)\n"
              << "  --top-p <float>       Top-p nucleus sampling (default: 0.9)\n"
              << "  --seed <int>          RNG seed (default: 42)\n";
}

std::vector<int32_t> parse_token_csv(const std::string& csv) {
    std::vector<int32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

int run_inspect(const std::string& model_path) {
    MinfInspectReport rep = LlamaModel::inspect_minf_v2(model_path);
    std::cout << "[inspect] File: " << model_path << "\n"
              << "[inspect] Size: " << rep.file_size_bytes << " bytes | Payload end: "
              << rep.payload_end_bytes << " bytes\n"
              << "[inspect] Config: dim=" << rep.header.dim
              << " hidden=" << rep.header.hidden_dim
              << " layers=" << rep.header.n_layers
              << " heads=" << rep.header.n_heads << "/" << rep.header.n_kv_heads
              << " vocab=" << rep.header.vocab_size
              << " tie=" << rep.header.tie_word_embeddings
              << " flags=0x" << std::hex << rep.header.flags << std::dec
              << " tensors=" << rep.tensors.size() << "\n";

    std::size_t passed = 0;
    for (const auto& t : rep.tensors) {
        if (t.crc_ok && t.aligned_64) {
            passed++;
        } else {
            std::cerr << "[FAIL] tensor=" << t.name
                      << " aligned_64=" << t.aligned_64
                      << " crc_hdr=0x" << std::hex << t.crc32_header
                      << " crc_calc=0x" << t.crc32_computed << std::dec << "\n";
        }
    }
    std::cout << "[inspect] Checksums verified: " << passed << "/" << rep.tensors.size() << "\n";
    return rep.all_valid ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string prompt = "Hello mini-infer";
    std::string tokens_csv;
    std::string backend_str = "avx2";
    std::string dump_dir;
    bool inspect_only = false;
    int32_t max_tokens = 16;
    SamplerConfig samp_cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--inspect") {
            inspect_only = true;
        } else if (arg == "--dump" && i + 1 < argc) {
            dump_dir = argv[++i];
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--tokens" && i + 1 < argc) {
            tokens_csv = argv[++i];
        } else if (arg == "--backend" && i + 1 < argc) {
            backend_str = argv[++i];
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::stoi(argv[++i]);
        } else if (arg == "--temp" && i + 1 < argc) {
            samp_cfg.temperature = std::stof(argv[++i]);
        } else if (arg == "--top-k" && i + 1 < argc) {
            samp_cfg.top_k = std::stoi(argv[++i]);
        } else if (arg == "--top-p" && i + 1 < argc) {
            samp_cfg.top_p = std::stof(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            samp_cfg.seed = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage();
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage();
        return 1;
    }

    if (inspect_only) {
        return run_inspect(model_path);
    }

    BackendType backend = BackendType::AVX2_FP32;
    if (backend_str == "naive") {
        backend = BackendType::NAIVE_FP32;
    } else if (backend_str == "avx2") {
        backend = BackendType::AVX2_FP32;
    } else if (backend_str == "int8") {
        backend = BackendType::AVX2_INT8;
    } else {
        std::cerr << "Unknown backend: " << backend_str << "\n";
        return 1;
    }

    const bool need_int8 = (backend == BackendType::AVX2_INT8);
    auto model = LlamaModel::load_from_minf(model_path, backend, need_int8);
    const auto& cfg = model->config();

    std::vector<int32_t> prompt_tokens = tokens_csv.empty()
        ? model->tokenizer().encode(prompt)
        : parse_token_csv(tokens_csv);
    if (prompt_tokens.empty()) {
        prompt_tokens.push_back(1);
    }

    const int32_t total_len = static_cast<int32_t>(prompt_tokens.size()) + max_tokens;
    const int32_t num_blocks = std::max<int32_t>(8, (total_len + cfg.kv_block_size - 1) / cfg.kv_block_size + 4);
    PagedKVCacheManager kv_cache(cfg, num_blocks);
    kv_cache.allocate_sequence(0);

    Sampler sampler(samp_cfg);
    std::vector<float> logits(cfg.vocab_size);
    std::vector<int32_t> generated;

    std::cout << "[mini-infer] Loaded model: dim=" << cfg.dim
              << " layers=" << cfg.n_layers
              << " heads=" << cfg.n_heads << "/" << cfg.n_kv_heads
              << " vocab=" << cfg.vocab_size
              << " backend=" << backend_name(backend) << "\n";
    std::cout << "[mini-infer] FP32 weights: " << (model->weight_fp32_bytes() / 1024.0) << " KB";
    if (model->has_int8_weights()) {
        std::cout << " | INT8 Q8_0 weights: " << (model->weight_int8_bytes() / 1024.0) << " KB";
    }
    std::cout << "\n";

    const auto t0 = std::chrono::steady_clock::now();
    if (!model->forward_prefill(0, prompt_tokens, 0, kv_cache, logits.data(), dump_dir)) {
        std::cerr << "Prefill failed\n";
        return 1;
    }
    const auto t_prefill = std::chrono::steady_clock::now();

    int32_t next_tok = sampler.sample(logits.data(), cfg.vocab_size);
    generated.push_back(next_tok);

    for (int32_t step = 1; step < max_tokens; ++step) {
        const int32_t pos = static_cast<int32_t>(prompt_tokens.size()) + step - 1;
        if (pos + 1 >= cfg.max_seq_len) {
            break;
        }
        if (!model->forward_token(0, next_tok, pos, kv_cache, logits.data())) {
            break;
        }
        next_tok = sampler.sample(logits.data(), cfg.vocab_size);
        generated.push_back(next_tok);
    }
    const auto t_end = std::chrono::steady_clock::now();

    const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t0).count();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    const double decode_tok_s = (generated.size() > 1 && decode_ms > 0.0)
        ? (static_cast<double>(generated.size() - 1) * 1000.0 / decode_ms)
        : 0.0;

    std::cout << "Prompt tokens (" << prompt_tokens.size() << "):";
    for (int32_t id : prompt_tokens) std::cout << " " << id;
    std::cout << "\nGenerated token IDs:";
    for (int32_t id : generated) std::cout << " " << id;
    std::cout << "\nDecoded text: " << model->tokenizer().decode_sequence(generated) << "\n";
    std::cout << "Prefill: " << prefill_ms << " ms | Decode: " << decode_ms << " ms ("
              << decode_tok_s << " tok/s) | Arena peak: "
              << (model->arena_peak_bytes() / 1024.0) << " KB\n";

    if (!dump_dir.empty()) {
        std::filesystem::create_directories(dump_dir);
        std::ofstream jf(dump_dir + "/greedy_tokens.json");
        jf << "{\n  \"prompt_tokens\": [";
        for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
            if (i > 0) jf << ", ";
            jf << prompt_tokens[i];
        }
        jf << "],\n  \"generated_tokens\": [";
        for (std::size_t i = 0; i < generated.size(); ++i) {
            if (i > 0) jf << ", ";
            jf << generated[i];
        }
        jf << "]\n}\n";
    }

    kv_cache.free_sequence(0);
    return 0;
}
