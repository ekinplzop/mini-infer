#include "mini_infer/kernels.h"
#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"
#include "mini_infer/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace mini_infer;

namespace {

struct Args {
    std::string qwen05_q8 = "models/qwen2.5-0.5b-instruct-q8_0.minf";
    std::string qwen05_q4 = "models/qwen2.5-0.5b-instruct-q4_0.minf";
    std::string qwen05_fp = "models/qwen2.5-0.5b-instruct-fp32.minf";
    std::string qwen15_q8 = "models/qwen2.5-1.5b-instruct-q8_0.minf";
    std::string qwen15_q4 = "models/qwen2.5-1.5b-instruct-q4_0.minf";
    std::string qwen15_fp = "models/qwen2.5-1.5b-instruct-fp32.minf";
    std::string llama1b_q8 = "models/llama-3.2-1b-instruct-q8_0.minf";
    std::string llama1b_q4 = "models/llama-3.2-1b-instruct-q4_0.minf";
    std::string llama1b_fp = "models/llama-3.2-1b-instruct-fp32.minf";
    std::string out_json  = "build/bench_phase11.json";
    int32_t prompt_len = 128;
    int32_t gen_len    = 64;
};

struct PerfRow {
    int32_t threads = 4;
    bool    vnni = false;
    double  weight_mb = 0.0;
    double  prefill_ms = 0.0;
    double  prefill_tok_s = 0.0;
    double  decode_ms = 0.0;
    double  decode_tok_s = 0.0;
};

PerfRow measure_model(
    LlamaModel& model,
    int32_t threads,
    bool vnni,
    int32_t prompt_len,
    int32_t gen_len,
    int32_t runs = 2) {
    set_num_threads(threads);
    set_avx_vnni_enabled(vnni);
    const auto& cfg = model.config();

    std::vector<int32_t> prompt(prompt_len);
    for (int32_t i = 0; i < prompt_len; ++i) {
        prompt[i] = (i * 37 + 100) % std::min<int32_t>(cfg.vocab_size, 50000);
    }

    const int32_t need_blocks = (prompt_len + gen_len + cfg.kv_block_size - 1) / cfg.kv_block_size + 4;
    std::vector<float> logits(cfg.vocab_size);
    Sampler sampler(SamplerConfig{0.0f, 0, 1.0f, 42});

    // Warmup
    {
        PagedKVCacheManager kv(cfg, need_blocks);
        kv.allocate_sequence(0);
        model.forward_prefill(0, prompt, 0, kv, logits.data());
        int32_t tok = sampler.sample(logits.data(), cfg.vocab_size);
        for (int32_t s = 0; s < 4; ++s) {
            model.forward_token(0, tok, prompt_len + s, kv, logits.data());
            tok = sampler.sample(logits.data(), cfg.vocab_size);
        }
        kv.free_sequence(0);
    }

    double best_prefill_ms = 1e30;
    double best_decode_ms  = 1e30;
    for (int32_t r = 0; r < runs; ++r) {
        PagedKVCacheManager kv(cfg, need_blocks);
        kv.allocate_sequence(0);
        const auto t0 = std::chrono::steady_clock::now();
        model.forward_prefill(0, prompt, 0, kv, logits.data());
        const auto t1 = std::chrono::steady_clock::now();
        int32_t tok = sampler.sample(logits.data(), cfg.vocab_size);
        for (int32_t s = 0; s < gen_len; ++s) {
            model.forward_token(0, tok, prompt_len + s, kv, logits.data());
            tok = sampler.sample(logits.data(), cfg.vocab_size);
        }
        const auto t2 = std::chrono::steady_clock::now();
        kv.free_sequence(0);

        const double pm = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double dm = std::chrono::duration<double, std::milli>(t2 - t1).count();
        if (pm < best_prefill_ms) best_prefill_ms = pm;
        if (dm < best_decode_ms) best_decode_ms = dm;
    }

    PerfRow row;
    row.threads = threads;
    row.vnni = is_avx_vnni_enabled();
    row.weight_mb = (model.is_q4_only() ? model.weight_q4_bytes() : model.weight_int8_bytes()) / (1024.0 * 1024.0);
    row.prefill_ms = best_prefill_ms;
    row.prefill_tok_s = static_cast<double>(prompt_len) * 1000.0 / best_prefill_ms;
    row.decode_ms = best_decode_ms;
    row.decode_tok_s = static_cast<double>(gen_len) * 1000.0 / best_decode_ms;
    return row;
}

double eval_ppl(LlamaModel& model, const std::vector<int32_t>& tokens, int32_t threads = 4) {
    set_num_threads(threads);
    const auto& cfg = model.config();
    const int32_t blocks = (static_cast<int32_t>(tokens.size()) + cfg.kv_block_size - 1) / cfg.kv_block_size + 4;
    PagedKVCacheManager kv(cfg, std::max<int32_t>(8, blocks));
    kv.allocate_sequence(0);
    std::vector<float> logits(cfg.vocab_size);
    double sum_nll = 0.0;
    for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
        if (!model.forward_token(0, tokens[i], static_cast<int32_t>(i), kv, logits.data())) {
            kv.free_sequence(0);
            return -1.0;
        }
        const int32_t target = tokens[i + 1];
        double max_l = logits[0];
        for (int32_t v = 1; v < cfg.vocab_size; ++v) {
            if (logits[v] > max_l) max_l = logits[v];
        }
        double sum_exp = 0.0;
        for (int32_t v = 0; v < cfg.vocab_size; ++v) {
            sum_exp += std::exp(static_cast<double>(logits[v]) - max_l);
        }
        sum_nll += -(static_cast<double>(logits[target]) - (max_l + std::log(sum_exp)));
    }
    kv.free_sequence(0);
    return std::exp(sum_nll / static_cast<double>(tokens.size() - 1));
}

} // namespace

int main() {
    Args args;
    const bool hw_vnni = cpu_supports_avx_vnni();
    std::cout << "[phase11] CPU AVX-VNNI supported: " << (hw_vnni ? "YES" : "NO")
              << " | p=" << args.prompt_len << " n=" << args.gen_len << "\n";

    const std::string ppl_text =
        "Modern large language model inference is fundamentally split into two distinct regimes: "
        "compute-bound prefill and memory-bandwidth-bound autoregressive decode. "
        "During prefill, processing a long user prompt enables high arithmetic intensity through "
        "batched matrix-matrix multiplication (GEMM), where register tiling and cache reuse allow "
        "CPUs and GPUs to saturate compute units. Conversely, during token-by-token generation, "
        "each step multiplies a matrix by a single activation vector (GEMV), yielding an arithmetic "
        "intensity near 0.5 FLOPs per byte in FP32. Consequently, weight quantization such as symmetric "
        "group-wise INT8 (Q8_0) reduces DRAM traffic by over 3.5x while preserving numerical fidelity.\n\n"
        "在现代大模型推理引擎中，PagedAttention 通过固定大小的物理块池与逻辑页表消除了连续预分配带来的"
        "内外部碎片问题，并支持基于引用计数的写时复制（Copy-on-Write）系统提示词前缀共享。"
        "结合迭代级 Continuous Batching 调度器与预分配对齐的 Arena 内存池，引擎可以在单机有限内存下"
        "稳定服务长上下文与高并发请求，同时避免推理热路径中的动态堆分配抖动与缓存伪共享。";

    // Bench 1: Qwen2.5-0.5B Q8_0 sweep across t={1,4,8,12} (AVX2 vs AVX-VNNI on spin ThreadPool)
    std::vector<PerfRow> q05_q8_avx2, q05_q8_vnni;
    const std::vector<int32_t> thread_list = {1, 4, 8, 12};
    std::vector<int32_t> ppl_tokens;
    double ppl_05_q8 = 0.0, ppl_05_q4 = 0.0, ppl_05_fp = 0.0;
    PerfRow q05_q4_t4{}, q05_q4_t12{};
    {
        std::cout << "\n[Bench 1] Qwen2.5-0.5B-Instruct Q8_0 (Spin ThreadPool: AVX2 vs AVX-VNNI)...\n";
        auto m_q8 = LlamaModel::load_from_minf(args.qwen05_q8, BackendType::AVX2_INT8, true);
        ppl_tokens = m_q8->tokenizer().encode(ppl_text);
        for (int32_t th : thread_list) {
            const PerfRow ra = measure_model(*m_q8, th, false, args.prompt_len, args.gen_len, 2);
            q05_q8_avx2.push_back(ra);
            std::cout << std::fixed << std::setprecision(2)
                      << "  t=" << std::setw(2) << th << " AVX2    : prefill=" << ra.prefill_tok_s
                      << " tok/s | decode=" << ra.decode_tok_s << " tok/s\n";
            if (hw_vnni) {
                const PerfRow rv = measure_model(*m_q8, th, true, args.prompt_len, args.gen_len, 2);
                q05_q8_vnni.push_back(rv);
                std::cout << "  t=" << std::setw(2) << th << " AVX-VNNI: prefill=" << rv.prefill_tok_s
                          << " tok/s | decode=" << rv.decode_tok_s << " tok/s ("
                          << (rv.decode_tok_s / ra.decode_tok_s) << "x decode, "
                          << (rv.prefill_tok_s / ra.prefill_tok_s) << "x prefill)\n";
            }
        }
        set_avx_vnni_enabled(hw_vnni);
        ppl_05_q8 = eval_ppl(*m_q8, ppl_tokens, 4);
    }

    if (std::filesystem::exists(args.qwen05_q4)) {
        std::cout << "\n[Bench 2A] Qwen2.5-0.5B-Instruct Q4_0 W4A8...\n";
        auto m_q4 = LlamaModel::load_from_minf(args.qwen05_q4, BackendType::AVX2_Q4, false);
        q05_q4_t4 = measure_model(*m_q4, 4, hw_vnni, args.prompt_len, args.gen_len, 2);
        q05_q4_t12 = measure_model(*m_q4, 12, hw_vnni, args.prompt_len, args.gen_len, 2);
        ppl_05_q4 = eval_ppl(*m_q4, ppl_tokens, 4);
        std::cout << std::fixed << std::setprecision(2)
                  << "  0.5B Q4_0 (" << q05_q4_t4.weight_mb << " MB): t=4 prefill=" << q05_q4_t4.prefill_tok_s
                  << " tok/s decode=" << q05_q4_t4.decode_tok_s << " tok/s | t=12 decode="
                  << q05_q4_t12.decode_tok_s << " tok/s | ppl=" << ppl_05_q4 << "\n";
    }
    if (std::filesystem::exists(args.qwen05_fp)) {
        auto m_fp = LlamaModel::load_from_minf(args.qwen05_fp, BackendType::AVX2_FP32, false);
        ppl_05_fp = eval_ppl(*m_fp, ppl_tokens, 4);
        std::cout << "  0.5B FP32 ppl=" << ppl_05_fp
                  << " | Q8_0 diff=" << (std::fabs(ppl_05_q8 - ppl_05_fp) / ppl_05_fp * 100.0) << "%"
                  << " | Q4_0 diff=" << (std::fabs(ppl_05_q4 - ppl_05_fp) / ppl_05_fp * 100.0) << "%\n";
    }

    // Bench 2B: Qwen2.5-1.5B Q4_0 vs Q8_0 vs FP32 PPL
    PerfRow q15_q8_t4{}, q15_q4_t4{}, q15_q4_t12{};
    double ppl_15_fp = 0.0, ppl_15_q8 = 0.0, ppl_15_q4 = 0.0;
    if (std::filesystem::exists(args.qwen15_q8) && std::filesystem::exists(args.qwen15_q4)) {
        std::cout << "\n[Bench 2B] Qwen2.5-1.5B-Instruct Q4_0 vs Q8_0...\n";
        {
            auto m15_q8 = LlamaModel::load_from_minf(args.qwen15_q8, BackendType::AVX2_INT8, true);
            q15_q8_t4 = measure_model(*m15_q8, 4, hw_vnni, args.prompt_len, args.gen_len, 2);
            ppl_15_q8 = eval_ppl(*m15_q8, ppl_tokens, 4);
            std::cout << std::fixed << std::setprecision(2)
                      << "  1.5B Q8_0 (" << q15_q8_t4.weight_mb << " MB): t=4 prefill=" << q15_q8_t4.prefill_tok_s
                      << " tok/s decode=" << q15_q8_t4.decode_tok_s << " tok/s | ppl=" << ppl_15_q8 << "\n";
        }
        {
            auto m15_q4 = LlamaModel::load_from_minf(args.qwen15_q4, BackendType::AVX2_Q4, false);
            q15_q4_t4 = measure_model(*m15_q4, 4, hw_vnni, args.prompt_len, args.gen_len, 2);
            q15_q4_t12 = measure_model(*m15_q4, 12, hw_vnni, args.prompt_len, args.gen_len, 2);
            ppl_15_q4 = eval_ppl(*m15_q4, ppl_tokens, 4);
            std::cout << std::fixed << std::setprecision(2)
                      << "  1.5B Q4_0 (" << q15_q4_t4.weight_mb << " MB): t=4 prefill=" << q15_q4_t4.prefill_tok_s
                      << " tok/s decode=" << q15_q4_t4.decode_tok_s << " tok/s ("
                      << (q15_q4_t4.decode_tok_s / q15_q8_t4.decode_tok_s) << "x vs Q8_0) | t=12 decode="
                      << q15_q4_t12.decode_tok_s << " tok/s | ppl=" << ppl_15_q4 << "\n";
        }
        if (std::filesystem::exists(args.qwen15_fp)) {
            auto m15_fp = LlamaModel::load_from_minf(args.qwen15_fp, BackendType::AVX2_FP32, false);
            ppl_15_fp = eval_ppl(*m15_fp, ppl_tokens, 4);
            std::cout << "  1.5B FP32 ppl=" << ppl_15_fp
                      << " | Q8_0 diff=" << (std::fabs(ppl_15_q8 - ppl_15_fp) / ppl_15_fp * 100.0) << "%"
                      << " | Q4_0 diff=" << (std::fabs(ppl_15_q4 - ppl_15_fp) / ppl_15_fp * 100.0) << "%\n";
        }
    }

    // Bench 2C: Llama-3.2-1B-Instruct Q4_0 vs Q8_0 vs FP32 PPL
    PerfRow l1_q8_t4{}, l1_q4_t4{}, l1_q4_t12{};
    std::vector<int32_t> llama_ppl_tokens;
    double ppl_l1_fp = 0.0, ppl_l1_q8 = 0.0, ppl_l1_q4 = 0.0;
    if (std::filesystem::exists(args.llama1b_q8) && std::filesystem::exists(args.llama1b_q4)) {
        std::cout << "\n[Bench 2C] Llama-3.2-1B-Instruct Q4_0 vs Q8_0...\n";
        {
            auto ml1_q8 = LlamaModel::load_from_minf(args.llama1b_q8, BackendType::AVX2_INT8, true);
            llama_ppl_tokens = ml1_q8->tokenizer().encode(ppl_text);
            l1_q8_t4 = measure_model(*ml1_q8, 4, hw_vnni, args.prompt_len, args.gen_len, 2);
            ppl_l1_q8 = eval_ppl(*ml1_q8, llama_ppl_tokens, 4);
            std::cout << std::fixed << std::setprecision(2)
                      << "  Llama-3.2-1B Q8_0 (" << l1_q8_t4.weight_mb << " MB, ppl_tok=" << llama_ppl_tokens.size()
                      << "): t=4 prefill=" << l1_q8_t4.prefill_tok_s
                      << " tok/s decode=" << l1_q8_t4.decode_tok_s << " tok/s | ppl=" << ppl_l1_q8 << "\n";
        }
        {
            auto ml1_q4 = LlamaModel::load_from_minf(args.llama1b_q4, BackendType::AVX2_Q4, false);
            l1_q4_t4 = measure_model(*ml1_q4, 4, hw_vnni, args.prompt_len, args.gen_len, 2);
            l1_q4_t12 = measure_model(*ml1_q4, 12, hw_vnni, args.prompt_len, args.gen_len, 2);
            ppl_l1_q4 = eval_ppl(*ml1_q4, llama_ppl_tokens, 4);
            std::cout << std::fixed << std::setprecision(2)
                      << "  Llama-3.2-1B Q4_0 (" << l1_q4_t4.weight_mb << " MB): t=4 prefill=" << l1_q4_t4.prefill_tok_s
                      << " tok/s decode=" << l1_q4_t4.decode_tok_s << " tok/s ("
                      << (l1_q4_t4.decode_tok_s / l1_q8_t4.decode_tok_s) << "x vs Q8_0) | t=12 decode="
                      << l1_q4_t12.decode_tok_s << " tok/s | ppl=" << ppl_l1_q4 << "\n";
        }
        if (std::filesystem::exists(args.llama1b_fp)) {
            auto ml1_fp = LlamaModel::load_from_minf(args.llama1b_fp, BackendType::AVX2_FP32, false);
            ppl_l1_fp = eval_ppl(*ml1_fp, llama_ppl_tokens, 4);
            std::cout << "  Llama-3.2-1B FP32 ppl=" << ppl_l1_fp
                      << " | Q8_0 diff=" << (std::fabs(ppl_l1_q8 - ppl_l1_fp) / ppl_l1_fp * 100.0) << "%"
                      << " | Q4_0 diff=" << (std::fabs(ppl_l1_q4 - ppl_l1_fp) / ppl_l1_fp * 100.0) << "%\n";
        }
    }

    std::filesystem::create_directories(std::filesystem::path(args.out_json).parent_path());
    std::ofstream jf(args.out_json);
    jf << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"cpu_supports_avx_vnni\": " << (hw_vnni ? "true" : "false") << ",\n"
       << "  \"prompt_len\": " << args.prompt_len << ",\n"
       << "  \"gen_len\": " << args.gen_len << ",\n"
       << "  \"ppl_tokens\": " << ppl_tokens.size() << ",\n"
       << "  \"qwen05_q8_avx2\": [\n";
    for (std::size_t i = 0; i < q05_q8_avx2.size(); ++i) {
        const auto& r = q05_q8_avx2[i];
        jf << "    {\"threads\": " << r.threads << ", \"weight_mb\": " << r.weight_mb
           << ", \"prefill_tok_s\": " << r.prefill_tok_s << ", \"decode_tok_s\": " << r.decode_tok_s << "}"
           << (i + 1 < q05_q8_avx2.size() ? "," : "") << "\n";
    }
    jf << "  ],\n  \"qwen05_q8_vnni\": [\n";
    for (std::size_t i = 0; i < q05_q8_vnni.size(); ++i) {
        const auto& r = q05_q8_vnni[i];
        jf << "    {\"threads\": " << r.threads << ", \"weight_mb\": " << r.weight_mb
           << ", \"prefill_tok_s\": " << r.prefill_tok_s << ", \"decode_tok_s\": " << r.decode_tok_s << "}"
           << (i + 1 < q05_q8_vnni.size() ? "," : "") << "\n";
    }
    jf << "  ],\n"
       << "  \"qwen05_summary\": {\n"
       << "    \"q4_weight_mb\": " << q05_q4_t4.weight_mb << ",\n"
       << "    \"q4_t4_prefill_tok_s\": " << q05_q4_t4.prefill_tok_s << ",\n"
       << "    \"q4_t4_decode_tok_s\": " << q05_q4_t4.decode_tok_s << ",\n"
       << "    \"q4_t12_decode_tok_s\": " << q05_q4_t12.decode_tok_s << ",\n"
       << "    \"ppl_fp32\": " << ppl_05_fp << ",\n"
       << "    \"ppl_q8_0\": " << ppl_05_q8 << ",\n"
       << "    \"ppl_q4_0\": " << ppl_05_q4 << ",\n"
       << "    \"q4_ppl_rel_diff_pct\": " << (ppl_05_fp > 0 ? std::fabs(ppl_05_q4 - ppl_05_fp) / ppl_05_fp * 100.0 : 0.0) << "\n"
       << "  },\n"
       << "  \"qwen15_summary\": {\n"
       << "    \"q8_weight_mb\": " << q15_q8_t4.weight_mb << ",\n"
       << "    \"q8_t4_prefill_tok_s\": " << q15_q8_t4.prefill_tok_s << ",\n"
       << "    \"q8_t4_decode_tok_s\": " << q15_q8_t4.decode_tok_s << ",\n"
       << "    \"q4_weight_mb\": " << q15_q4_t4.weight_mb << ",\n"
       << "    \"q4_t4_prefill_tok_s\": " << q15_q4_t4.prefill_tok_s << ",\n"
       << "    \"q4_t4_decode_tok_s\": " << q15_q4_t4.decode_tok_s << ",\n"
       << "    \"q4_t12_decode_tok_s\": " << q15_q4_t12.decode_tok_s << ",\n"
       << "    \"ppl_fp32\": " << ppl_15_fp << ",\n"
       << "    \"ppl_q8_0\": " << ppl_15_q8 << ",\n"
       << "    \"ppl_q4_0\": " << ppl_15_q4 << ",\n"
       << "    \"q4_ppl_rel_diff_pct\": " << (ppl_15_fp > 0 ? std::fabs(ppl_15_q4 - ppl_15_fp) / ppl_15_fp * 100.0 : 0.0) << "\n"
       << "  },\n"
       << "  \"llama1b_summary\": {\n"
       << "    \"ppl_tokens\": " << llama_ppl_tokens.size() << ",\n"
       << "    \"q8_weight_mb\": " << l1_q8_t4.weight_mb << ",\n"
       << "    \"q8_t4_prefill_tok_s\": " << l1_q8_t4.prefill_tok_s << ",\n"
       << "    \"q8_t4_decode_tok_s\": " << l1_q8_t4.decode_tok_s << ",\n"
       << "    \"q4_weight_mb\": " << l1_q4_t4.weight_mb << ",\n"
       << "    \"q4_t4_prefill_tok_s\": " << l1_q4_t4.prefill_tok_s << ",\n"
       << "    \"q4_t4_decode_tok_s\": " << l1_q4_t4.decode_tok_s << ",\n"
       << "    \"q4_t12_decode_tok_s\": " << l1_q4_t12.decode_tok_s << ",\n"
       << "    \"ppl_fp32\": " << ppl_l1_fp << ",\n"
       << "    \"ppl_q8_0\": " << ppl_l1_q8 << ",\n"
       << "    \"ppl_q4_0\": " << ppl_l1_q4 << ",\n"
       << "    \"q8_ppl_rel_diff_pct\": " << (ppl_l1_fp > 0 ? std::fabs(ppl_l1_q8 - ppl_l1_fp) / ppl_l1_fp * 100.0 : 0.0) << ",\n"
       << "    \"q4_ppl_rel_diff_pct\": " << (ppl_l1_fp > 0 ? std::fabs(ppl_l1_q4 - ppl_l1_fp) / ppl_l1_fp * 100.0 : 0.0) << "\n"
       << "  }\n"
       << "}\n";

    std::cout << "\n[phase11] Report written to " << args.out_json << "\n";
    return 0;
}
