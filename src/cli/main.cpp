#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"
#include "mini_infer/thread_pool.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace mini_infer;

namespace {

void print_usage() {
    std::cout << "mini-infer CLI (C++20 LLM Inference Engine)\n"
              << "Usage: mini_infer_cli --model <path.minf> [options]\n"
              << "Options:\n"
              << "  --model <path>        Path to .minf model weights (required)\n"
              << "  --inspect             Validate .minf v2 tensor directory & CRC32 checksums\n"
              << "  --dump <dir>          Dump prefill hidden states & logits + greedy_tokens.json\n"
              << "  --tokenize <text>     Encode text with C++ BPE tokenizer and print IDs\n"
              << "  --tokenize-batch <in.bin> <out.bin>\n"
              << "                        Batch encode/decode binary cases for parity testing\n"
              << "  --chat                Interactive / piped multi-turn ChatML streaming mode\n"
              << "  --system <text>       System prompt for --chat mode\n"
              << "  --prompt <text>       Input prompt string\n"
              << "  --tokens <ids>        Comma-separated token IDs (e.g. 1,2,3,4)\n"
              << "  --backend <mode>      naive | avx2 | int8 | q4 (default: avx2)\n"
              << "  --kv-dtype <type>     fp32 | fp16 (default: fp32)\n"
              << "  --threads <N>         OpenMP thread count (default: runtime default)\n"
              << "  --eval-ppl <toks.bin> Compute teacher-forced PPL on binary token IDs\n"
              << "  --max-tokens <N>      Max tokens to generate per turn (default: 64 in chat, 16 otherwise)\n"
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

int run_tokenize_batch(const Tokenizer& tok, const std::string& in_path, const std::string& out_path) {
    std::ifstream in(in_path, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Failed to open input batch: " << in_path << "\n";
        return 1;
    }
    std::ofstream out(out_path, std::ios::binary);
    if (!out.is_open()) {
        std::cerr << "Failed to open output batch: " << out_path << "\n";
        return 1;
    }

    uint32_t num_cases = 0;
    in.read(reinterpret_cast<char*>(&num_cases), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&num_cases), sizeof(uint32_t));

    for (uint32_t c = 0; c < num_cases; ++c) {
        uint32_t byte_len = 0;
        in.read(reinterpret_cast<char*>(&byte_len), sizeof(uint32_t));
        std::string text(byte_len, '\0');
        if (byte_len > 0) {
            in.read(text.data(), byte_len);
        }

        const std::vector<int32_t> ids = tok.encode(text);
        const std::string decoded = tok.decode_sequence(ids);

        StreamingDecoder sdec(tok);
        std::string streamed;
        for (int32_t id : ids) {
            streamed += sdec.push(id);
        }
        streamed += sdec.flush();

        const uint32_t n_ids = static_cast<uint32_t>(ids.size());
        const uint32_t dec_len = static_cast<uint32_t>(decoded.size());
        const uint32_t str_len = static_cast<uint32_t>(streamed.size());

        out.write(reinterpret_cast<const char*>(&n_ids), sizeof(uint32_t));
        if (n_ids > 0) {
            out.write(reinterpret_cast<const char*>(ids.data()), n_ids * sizeof(int32_t));
        }
        out.write(reinterpret_cast<const char*>(&dec_len), sizeof(uint32_t));
        if (dec_len > 0) {
            out.write(decoded.data(), dec_len);
        }
        out.write(reinterpret_cast<const char*>(&str_len), sizeof(uint32_t));
        if (str_len > 0) {
            out.write(streamed.data(), str_len);
        }
    }
    return 0;
}

int run_eval_ppl(LlamaModel& model, const std::string& tok_path, KVDType kv_dtype) {
    std::ifstream in(tok_path, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Failed to open PPL token file: " << tok_path << "\n";
        return 1;
    }
    uint32_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(uint32_t));
    if (count < 2) {
        std::cerr << "PPL token file needs at least 2 tokens\n";
        return 1;
    }
    std::vector<int32_t> tokens(count);
    in.read(reinterpret_cast<char*>(tokens.data()), count * sizeof(int32_t));

    ModelConfig kv_cfg = model.config();
    kv_cfg.kv_dtype = kv_dtype;
    const int32_t num_blocks = std::max<int32_t>(
        8,
        (static_cast<int32_t>(count) + kv_cfg.kv_block_size - 1) / kv_cfg.kv_block_size + 4);
    PagedKVCacheManager kv_cache(kv_cfg, num_blocks);
    kv_cache.allocate_sequence(0);

    std::vector<float> logits(kv_cfg.vocab_size);
    double sum_nll = 0.0;
    const auto t0 = std::chrono::steady_clock::now();

    for (uint32_t i = 0; i + 1 < count; ++i) {
        if (!model.forward_token(0, tokens[i], static_cast<int32_t>(i), kv_cache, logits.data())) {
            std::cerr << "forward_token failed at pos " << i << "\n";
            return 1;
        }
        const int32_t target = tokens[i + 1];
        double max_l = logits[0];
        for (int32_t v = 1; v < kv_cfg.vocab_size; ++v) {
            if (logits[v] > max_l) max_l = logits[v];
        }
        double sum_exp = 0.0;
        for (int32_t v = 0; v < kv_cfg.vocab_size; ++v) {
            sum_exp += std::exp(static_cast<double>(logits[v]) - max_l);
        }
        const double log_z = max_l + std::log(sum_exp);
        const double log_p = static_cast<double>(logits[target]) - log_z;
        sum_nll += -log_p;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double mean_nll = sum_nll / static_cast<double>(count - 1);
    const double ppl = std::exp(mean_nll);

    std::cout << std::fixed << std::setprecision(6)
              << "[ppl] tokens=" << count
              << " backend=" << backend_name(model.backend())
              << " kv=" << kv_dtype_name(kv_dtype)
              << " mean_nll=" << mean_nll
              << " ppl=" << ppl
              << " elapsed_ms=" << std::setprecision(2) << ms << "\n";
    kv_cache.free_sequence(0);
    return 0;
}

int run_chat_mode(
    LlamaModel& model,
    const std::string& system_prompt,
    const std::string& single_prompt,
    int32_t max_tokens,
    SamplerConfig samp_cfg,
    KVDType kv_dtype) {
    ModelConfig cfg = model.config();
    cfg.kv_dtype = kv_dtype;
    const Tokenizer& tok = model.tokenizer();

    // Pre-allocate generous paged KV blocks for multi-turn incremental conversation (e.g., up to 4096 tokens)
    const int32_t max_ctx_tokens = std::min<int32_t>(cfg.max_seq_len, 4096);
    const int32_t num_blocks = std::max<int32_t>(16, (max_ctx_tokens + cfg.kv_block_size - 1) / cfg.kv_block_size);
    PagedKVCacheManager kv_cache(cfg, num_blocks);
    kv_cache.allocate_sequence(0);

    Sampler sampler(samp_cfg, cfg.vocab_size);
    std::vector<float> logits(cfg.vocab_size);
    StreamingDecoder sdec(tok);

    int32_t cur_pos = 0;
    bool has_unfed_token = false;
    int32_t unfed_token = -1;
    int32_t turn = 0;

    const bool use_llama3_chat =
        (tok.special_token_id("<|start_header_id|>") >= 0) &&
        (tok.special_token_id("<|eot_id|>") >= 0);
    const std::string effective_system =
        (system_prompt.empty() && use_llama3_chat) ? "You are a helpful assistant." : system_prompt;

    auto process_turn = [&](const std::string& user_text) -> bool {
        turn += 1;
        std::string delta_text;
        if (use_llama3_chat) {
            if (turn == 1) {
                delta_text = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                           + effective_system + "<|eot_id|>"
                           + "<|start_header_id|>user<|end_header_id|>\n\n" + user_text
                           + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
            } else {
                delta_text = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + user_text
                           + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
            }
        } else {
            if (turn == 1) {
                delta_text = "<|im_start|>system\n" + effective_system + "<|im_end|>\n"
                           + "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
            } else {
                delta_text = "<|im_end|>\n<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
            }
        }

        std::vector<int32_t> delta_tokens;
        if (has_unfed_token) {
            delta_tokens.push_back(unfed_token);
            has_unfed_token = false;
        }
        std::vector<int32_t> encoded = tok.encode(delta_text);
        delta_tokens.insert(delta_tokens.end(), encoded.begin(), encoded.end());

        if (cur_pos + static_cast<int32_t>(delta_tokens.size()) + 1 >= max_ctx_tokens) {
            std::cerr << "\n[chat] Context limit reached (" << max_ctx_tokens << " tokens).\n";
            return false;
        }

        std::cerr << "[chat] Turn " << turn << ": reusing " << cur_pos
                  << " KV tokens from cache, prefilling " << delta_tokens.size() << " new tokens\n";

        const auto t0 = std::chrono::steady_clock::now();
        if (!model.forward_prefill(0, delta_tokens, cur_pos, kv_cache, logits.data())) {
            std::cerr << "[chat] Prefill failed\n";
            return false;
        }
        cur_pos += static_cast<int32_t>(delta_tokens.size());
        const auto t_prefill = std::chrono::steady_clock::now();

        sdec.reset();
        std::cout << "Assistant: " << std::flush;

        int32_t next_tok = sampler.sample(logits.data(), cfg.vocab_size);
        int32_t generated_count = 0;

        while (generated_count < max_tokens) {
            if (tok.is_eos_token(next_tok)) {
                break;
            }
            const std::string piece = sdec.push(next_tok);
            if (!piece.empty()) {
                std::cout << piece << std::flush;
            }
            generated_count += 1;
            if (generated_count >= max_tokens || cur_pos + 1 >= max_ctx_tokens) {
                unfed_token = next_tok;
                has_unfed_token = true;
                break;
            }
            if (!model.forward_token(0, next_tok, cur_pos, kv_cache, logits.data())) {
                break;
            }
            cur_pos += 1;
            next_tok = sampler.sample(logits.data(), cfg.vocab_size);
        }

        const std::string tail = sdec.flush();
        if (!tail.empty()) {
            std::cout << tail;
        }
        std::cout << "\n" << std::flush;

        const auto t_end = std::chrono::steady_clock::now();
        const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t0).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
        std::cerr << "[chat] Turn " << turn << " generated " << generated_count
                  << " tokens (prefill=" << std::fixed << std::setprecision(1) << prefill_ms
                  << " ms, decode=" << decode_ms << " ms, kv_len=" << kv_cache.seq_len(0) << ")\n";
        return true;
    };

    if (!single_prompt.empty()) {
        process_turn(single_prompt);
    } else {
        std::cout << "[mini-infer chat] Backend=" << backend_name(model.backend())
                  << " (type /exit or EOF to quit)\n";
        std::string line;
        while (true) {
            std::cout << "User> " << std::flush;
            if (!std::getline(std::cin, line)) {
                break;
            }
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line == "/exit" || line == "/quit") {
                break;
            }
            if (line.empty()) {
                continue;
            }
            if (!process_turn(line)) {
                break;
            }
        }
    }

    kv_cache.free_sequence(0);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    std::string model_path;
    std::string prompt;
    std::string system_prompt;
    std::string tokens_csv;
    std::string backend_str = "avx2";
    std::string kv_dtype_str = "fp32";
    int32_t num_threads = 0;
    std::string ppl_path;
    std::string dump_dir;
    std::string tokenize_text;
    bool has_tokenize = false;
    std::string batch_in;
    std::string batch_out;
    bool has_tokenize_batch = false;
    bool inspect_only = false;
    bool chat_mode = false;
    int32_t max_tokens = -1;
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
        } else if (arg == "--chat") {
            chat_mode = true;
        } else if (arg == "--system" && i + 1 < argc) {
            system_prompt = argv[++i];
        } else if (arg == "--dump" && i + 1 < argc) {
            dump_dir = argv[++i];
        } else if (arg == "--tokenize" && i + 1 < argc) {
            tokenize_text = argv[++i];
            has_tokenize = true;
        } else if (arg == "--tokenize-batch" && i + 2 < argc) {
            batch_in = argv[++i];
            batch_out = argv[++i];
            has_tokenize_batch = true;
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--tokens" && i + 1 < argc) {
            tokens_csv = argv[++i];
        } else if (arg == "--backend" && i + 1 < argc) {
            backend_str = argv[++i];
        } else if (arg == "--kv-dtype" && i + 1 < argc) {
            kv_dtype_str = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            num_threads = std::stoi(argv[++i]);
        } else if (arg == "--eval-ppl" && i + 1 < argc) {
            ppl_path = argv[++i];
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
    } else if (backend_str == "q4" || backend_str == "q4_0") {
        backend = BackendType::AVX2_Q4;
    } else {
        std::cerr << "Unknown backend: " << backend_str << "\n";
        return 1;
    }

    KVDType kv_dtype = KVDType::FP32;
    if (kv_dtype_str == "fp32") {
        kv_dtype = KVDType::FP32;
    } else if (kv_dtype_str == "fp16") {
        kv_dtype = KVDType::FP16;
    } else {
        std::cerr << "Unknown kv-dtype: " << kv_dtype_str << "\n";
        return 1;
    }

    if (num_threads > 0) {
        mini_infer::set_num_threads(num_threads);
    }

    const bool need_int8 = (backend == BackendType::AVX2_INT8) && !has_tokenize && !has_tokenize_batch;
    auto model = LlamaModel::load_from_minf(model_path, backend, need_int8);
    if (model->is_q4_only()) {
        backend = BackendType::AVX2_Q4;
    } else if (model->is_q8_only()) {
        backend = BackendType::AVX2_INT8;
    }

    if (!ppl_path.empty()) {
        return run_eval_ppl(*model, ppl_path, kv_dtype);
    }

    if (has_tokenize) {
        const std::vector<int32_t> ids = model->tokenizer().encode(tokenize_text);
        std::cout << "Tokens (" << ids.size() << "):";
        for (int32_t id : ids) std::cout << " " << id;
        std::cout << "\nDecoded: " << model->tokenizer().decode_sequence(ids) << "\n";
        return 0;
    }

    if (has_tokenize_batch) {
        return run_tokenize_batch(model->tokenizer(), batch_in, batch_out);
    }

    if (max_tokens < 0) {
        max_tokens = chat_mode ? 64 : 16;
    }

    if (chat_mode) {
        if (system_prompt.empty()) {
            const bool is_llama3_chat =
                (model->tokenizer().special_token_id("<|start_header_id|>") >= 0) &&
                (model->tokenizer().special_token_id("<|eot_id|>") >= 0);
            system_prompt = is_llama3_chat
                ? "You are a helpful assistant."
                : "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
        }
        return run_chat_mode(*model, system_prompt, prompt, max_tokens, samp_cfg, kv_dtype);
    }

    if (prompt.empty() && tokens_csv.empty()) {
        prompt = "Hello mini-infer";
    }

    ModelConfig cfg = model->config();
    cfg.kv_dtype = kv_dtype;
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

    Sampler sampler(samp_cfg, cfg.vocab_size);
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
    if (model->has_q4_weights()) {
        std::cout << " | Q4_0 weights: " << (model->weight_q4_bytes() / 1024.0) << " KB";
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
