#include "mini_infer/kernels.h"
#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"
#include "mini_infer/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace mini_infer;

namespace {

struct KernelColdRow {
    std::string name;
    int32_t out_dim = 0;
    int32_t in_dim = 0;
    int32_t pool_count = 0;
    double fp32_pool_mb = 0.0;
    double q8_pool_mb = 0.0;
    double naive_ms = 0.0;
    double avx2_ms = 0.0;
    double int8_ms = 0.0;
    double avx2_gb_s = 0.0;
    double int8_gb_s = 0.0;
};

struct ThreadSweepRow {
    int32_t threads = 1;
    double prefill_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
};

struct EndToEndRow {
    std::string backend;
    std::string model_file;
    int32_t threads = 1;
    int32_t prompt_len = 128;
    int32_t gen_len = 64;
    double weight_mb = 0.0;
    double prefill_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
};

KernelColdRow bench_cold_cache_gemv(int32_t threads) {
    // 24 distinct 2048x2048 matrices:
    //   FP32 pool = 24 * 16 MB = 384 MB (16x larger than 24 MB L3)
    //   Q8_0 pool = 24 * 4.5 MB = 108 MB (4.5x larger than 24 MB L3, > 96 MB target)
    constexpr int32_t kOut = 2048;
    constexpr int32_t kIn = 2048;
    constexpr int32_t kPool = 24;

    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<AlignedPtr<float>> fp32_pool;
    std::vector<QuantizedMatrixQ8> q8_pool;
    fp32_pool.reserve(kPool);
    q8_pool.reserve(kPool);

    const std::size_t elems = static_cast<std::size_t>(kOut) * kIn;
    for (int32_t p = 0; p < kPool; ++p) {
        auto w = make_aligned_array<float>(elems);
        for (std::size_t i = 0; i < elems; ++i) {
            w[i] = dist(rng);
        }
        q8_pool.push_back(quantize_fp32_to_q8_0(w.get(), kOut, kIn));
        fp32_pool.push_back(std::move(w));
    }

    auto x = make_aligned_array<float>(kIn);
    auto y = make_aligned_array<float>(kOut);
    for (int32_t i = 0; i < kIn; ++i) x[i] = dist(rng);
    ArenaAllocator scratch(1024 * 1024);

    // Warmup once
    mini_infer::set_num_threads(threads);
    gemv_fp32_avx2(y.get(), fp32_pool[0].get(), x.get(), kOut, kIn);
    scratch.reset();
    gemv_q8_0_avx2(y.get(), q8_pool[0], x.get(), &scratch);

    // Measure Naive scalar on 4 rotations
    mini_infer::set_num_threads(1);
    const auto tn0 = std::chrono::steady_clock::now();
    for (int32_t p = 0; p < 4; ++p) {
        gemv_fp32_naive(y.get(), fp32_pool[p].get(), x.get(), kOut, kIn);
    }
    const auto tn1 = std::chrono::steady_clock::now();
    const double naive_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count() / 4.0;

    // Measure AVX2 FP32 cold-cache rotating over all 24 matrices (384 MB)
    mini_infer::set_num_threads(threads);
    const auto ta0 = std::chrono::steady_clock::now();
    for (int32_t p = 0; p < kPool; ++p) {
        gemv_fp32_avx2(y.get(), fp32_pool[p].get(), x.get(), kOut, kIn);
    }
    const auto ta1 = std::chrono::steady_clock::now();
    const double avx2_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count() / static_cast<double>(kPool);

    // Measure AVX2 INT8 Q8_0 cold-cache rotating over all 24 matrices (108 MB)
    const auto tq0 = std::chrono::steady_clock::now();
    for (int32_t p = 0; p < kPool; ++p) {
        scratch.reset();
        gemv_q8_0_avx2(y.get(), q8_pool[p], x.get(), &scratch);
    }
    const auto tq1 = std::chrono::steady_clock::now();
    const double int8_ms = std::chrono::duration<double, std::milli>(tq1 - tq0).count() / static_cast<double>(kPool);

    const double fp32_bytes = static_cast<double>(elems) * sizeof(float);
    const double q8_bytes = static_cast<double>(q8_pool[0].memory_bytes());

    KernelColdRow row;
    row.name = "2048x2048x24 (Cold DRAM)";
    row.out_dim = kOut;
    row.in_dim = kIn;
    row.pool_count = kPool;
    row.fp32_pool_mb = (fp32_bytes * kPool) / (1024.0 * 1024.0);
    row.q8_pool_mb = (q8_bytes * kPool) / (1024.0 * 1024.0);
    row.naive_ms = naive_ms;
    row.avx2_ms = avx2_ms;
    row.int8_ms = int8_ms;
    row.avx2_gb_s = (fp32_bytes / 1e9) / (avx2_ms / 1000.0);
    row.int8_gb_s = (q8_bytes / 1e9) / (int8_ms / 1000.0);
    return row;
}

EndToEndRow bench_model_once(
    LlamaModel& model,
    const std::string& model_file,
    BackendType bt,
    int32_t threads,
    int32_t prompt_len,
    int32_t gen_len,
    int32_t runs = 2) {
    mini_infer::set_num_threads(threads);
    model.set_backend(bt);

    const auto& cfg = model.config();
    std::vector<int32_t> prompt(prompt_len);
    for (int32_t i = 0; i < prompt_len; ++i) {
        prompt[i] = (i * 37 + 100) % std::min<int32_t>(cfg.vocab_size, 50000);
    }

    const int32_t need_blocks = (prompt_len + gen_len + cfg.kv_block_size - 1) / cfg.kv_block_size + 4;
    std::vector<float> logits(cfg.vocab_size);
    Sampler sampler(SamplerConfig{0.0f, 40, 0.9f, 42}, cfg.vocab_size);

    // Warmup run (short)
    {
        PagedKVCacheManager kv(cfg, need_blocks);
        kv.allocate_sequence(0);
        std::vector<int32_t> warm_p = {100, 200, 300, 400};
        model.forward_prefill(0, warm_p, 0, kv, logits.data());
        int32_t tok = sampler.sample(logits.data(), cfg.vocab_size);
        model.forward_token(0, tok, static_cast<int32_t>(warm_p.size()), kv, logits.data());
        kv.free_sequence(0);
    }

    double sum_prefill_ms = 0.0;
    double sum_decode_ms = 0.0;
    for (int32_t r = 0; r < runs; ++r) {
        PagedKVCacheManager kv(cfg, need_blocks);
        kv.allocate_sequence(0);

        const auto t0 = std::chrono::steady_clock::now();
        model.forward_prefill(0, prompt, 0, kv, logits.data());
        const auto t1 = std::chrono::steady_clock::now();

        int32_t tok = sampler.sample(logits.data(), cfg.vocab_size);
        for (int32_t g = 1; g < gen_len; ++g) {
            model.forward_token(0, tok, prompt_len + g - 1, kv, logits.data());
            tok = sampler.sample(logits.data(), cfg.vocab_size);
        }
        const auto t2 = std::chrono::steady_clock::now();

        sum_prefill_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        sum_decode_ms  += std::chrono::duration<double, std::milli>(t2 - t1).count();
        kv.free_sequence(0);
    }

    const double avg_prefill_ms = sum_prefill_ms / runs;
    const double avg_decode_ms = sum_decode_ms / runs;
    const double weight_bytes = (bt == BackendType::AVX2_INT8)
        ? static_cast<double>(model.weight_int8_bytes())
        : static_cast<double>(model.weight_fp32_bytes());

    EndToEndRow row;
    row.backend = backend_name(bt);
    row.model_file = model_file;
    row.threads = threads;
    row.prompt_len = prompt_len;
    row.gen_len = gen_len;
    row.weight_mb = weight_bytes / (1024.0 * 1024.0);
    row.prefill_ms = avg_prefill_ms;
    row.prefill_tok_s = static_cast<double>(prompt_len) * 1000.0 / avg_prefill_ms;
    row.decode_ms = avg_decode_ms;
    row.decode_tok_s = static_cast<double>(std::max<int32_t>(1, gen_len - 1)) * 1000.0 / avg_decode_ms;
    return row;
}

void write_json_report(
    const std::string& path,
    const KernelColdRow& cold_gemv,
    const std::vector<ThreadSweepRow>& sweep,
    int32_t best_threads,
    const std::vector<EndToEndRow>& e2e) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(path);
    out << std::fixed << std::setprecision(3);
    out << "{\n";
    out << "  \"hardware\": {\n"
        << "    \"max_threads\": " << std::thread::hardware_concurrency() << ",\n"
        << "    \"best_decode_threads\": " << best_threads << "\n"
        << "  },\n";
    out << "  \"cold_cache_gemv\": {\n"
        << "    \"shape\": \"" << cold_gemv.out_dim << "x" << cold_gemv.in_dim << "\",\n"
        << "    \"pool_count\": " << cold_gemv.pool_count << ",\n"
        << "    \"fp32_pool_mb\": " << cold_gemv.fp32_pool_mb << ",\n"
        << "    \"q8_pool_mb\": " << cold_gemv.q8_pool_mb << ",\n"
        << "    \"naive_ms\": " << cold_gemv.naive_ms << ",\n"
        << "    \"avx2_fp32_ms\": " << cold_gemv.avx2_ms << ",\n"
        << "    \"avx2_int8_ms\": " << cold_gemv.int8_ms << ",\n"
        << "    \"avx2_fp32_gb_s\": " << cold_gemv.avx2_gb_s << ",\n"
        << "    \"avx2_int8_gb_s\": " << cold_gemv.int8_gb_s << "\n"
        << "  },\n";
    out << "  \"thread_sweep_q8_0\": [\n";
    for (std::size_t i = 0; i < sweep.size(); ++i) {
        const auto& s = sweep[i];
        out << "    {\"threads\": " << s.threads
            << ", \"prefill_ms\": " << s.prefill_ms
            << ", \"prefill_tok_s\": " << s.prefill_tok_s
            << ", \"decode_ms\": " << s.decode_ms
            << ", \"decode_tok_s\": " << s.decode_tok_s << "}"
            << (i + 1 < sweep.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"end_to_end_real_model\": [\n";
    for (std::size_t i = 0; i < e2e.size(); ++i) {
        const auto& r = e2e[i];
        out << "    {\"backend\": \"" << r.backend << "\""
            << ", \"model\": \"" << r.model_file << "\""
            << ", \"threads\": " << r.threads
            << ", \"prompt_len\": " << r.prompt_len
            << ", \"gen_len\": " << r.gen_len
            << ", \"weight_mb\": " << r.weight_mb
            << ", \"prefill_ms\": " << r.prefill_ms
            << ", \"prefill_tok_s\": " << r.prefill_tok_s
            << ", \"decode_ms\": " << r.decode_ms
            << ", \"decode_tok_s\": " << r.decode_tok_s << "}"
            << (i + 1 < e2e.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string fp32_path = "models/qwen2.5-0.5b-instruct-fp32.minf";
    std::string q8_path   = "models/qwen2.5-0.5b-instruct-q8_0.minf";
    std::string single_q8_path;
    std::string json_path = "build/bench_phase5.json";
    int32_t prompt_len = 128;
    int32_t gen_len = 64;
    int32_t single_threads = 4;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--fp32-model" && i + 1 < argc) {
            fp32_path = argv[++i];
        } else if (arg == "--q8-model" && i + 1 < argc) {
            q8_path = argv[++i];
        } else if (arg == "--single-q8" && i + 1 < argc) {
            single_q8_path = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            single_threads = std::stoi(argv[++i]);
        } else if (arg == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "--prompt-len" && i + 1 < argc) {
            prompt_len = std::stoi(argv[++i]);
        } else if (arg == "--gen-len" && i + 1 < argc) {
            gen_len = std::stoi(argv[++i]);
        }
    }

    if (!single_q8_path.empty()) {
        if (!std::filesystem::exists(single_q8_path)) {
            std::cerr << "Missing Q8_0 .minf model: " << single_q8_path << "\n";
            return 1;
        }
        auto m = LlamaModel::load_from_minf(single_q8_path, BackendType::AVX2_INT8, false);
        EndToEndRow r = bench_model_once(*m, single_q8_path, BackendType::AVX2_INT8, single_threads, prompt_len, gen_len, 2);
        std::cout << std::fixed << std::setprecision(2)
                  << "[single-q8] model=" << single_q8_path
                  << " threads=" << single_threads
                  << " p=" << prompt_len << " n=" << gen_len
                  << " weight_mb=" << r.weight_mb
                  << " prefill_ms=" << r.prefill_ms
                  << " prefill_tok_s=" << r.prefill_tok_s
                  << " decode_ms=" << r.decode_ms
                  << " decode_tok_s=" << r.decode_tok_s << "\n";
        return 0;
    }

    if (!std::filesystem::exists(fp32_path) || !std::filesystem::exists(q8_path)) {
        std::cerr << "Missing real .minf model files:\n  fp32=" << fp32_path
                  << "\n  q8=" << q8_path << "\n";
        return 1;
    }

    std::cout << "=====================================================================\n";
    std::cout << "mini-infer Phase 5 Real-Model Cold-Cache Benchmark\n";
    std::cout << "=====================================================================\n";

    std::cout << "\nLoading offline Q8_0 model via mmap: " << q8_path << "\n";
    auto q8_model = LlamaModel::load_from_minf(q8_path, BackendType::AVX2_INT8, false);

    // 1. P/E core thread sweep on real 24-layer Qwen2.5-0.5B-Instruct (Q8_0)
    std::cout << "\n=== [1] P/E Core Thread Sweep (Real 24L Qwen2.5-0.5B-Instruct Q8_0, p="
              << prompt_len << ", n=" << gen_len << ") ===\n";
    std::vector<int32_t> thread_candidates = {1, 4, 6, 8, 12, 14, 20};
    std::vector<ThreadSweepRow> sweep;
    int32_t best_threads = 8;
    double best_decode_tok_s = -1.0;

    std::cout << std::left << std::setw(10) << "Threads"
              << std::setw(16) << "Prefill (ms)"
              << std::setw(16) << "Prefill (tok/s)"
              << std::setw(16) << "Decode (ms)"
              << std::setw(16) << "Decode (tok/s)" << "\n"
              << std::string(74, '-') << "\n";

    const int32_t hw_procs = std::max<int32_t>(1, static_cast<int32_t>(std::thread::hardware_concurrency()));
    for (int32_t t : thread_candidates) {
        if (t > hw_procs) continue;
        EndToEndRow res = bench_model_once(*q8_model, q8_path, BackendType::AVX2_INT8, t, prompt_len, gen_len, 2);
        ThreadSweepRow sr{t, res.prefill_ms, res.prefill_tok_s, res.decode_ms, res.decode_tok_s};
        sweep.push_back(sr);
        if (res.decode_tok_s > best_decode_tok_s) {
            best_decode_tok_s = res.decode_tok_s;
            best_threads = t;
        }
        std::cout << std::fixed << std::setprecision(2)
                  << std::setw(10) << t
                  << std::setw(16) << res.prefill_ms
                  << std::setw(16) << res.prefill_tok_s
                  << std::setw(16) << res.decode_ms
                  << std::setw(16) << res.decode_tok_s << "\n";
    }
    std::cout << "Optimal decode threads on i5-13500HX: " << best_threads
              << " (" << best_decode_tok_s << " tok/s)\n";

    // 2. Cold-Cache GEMV Bandwidth (>= 96 MB rotating weight pool)
    std::cout << "\n=== [2] Cold-Cache GEMV DRAM Bandwidth (>= 96 MB Rotating Pool, threads=" << best_threads << ") ===\n";
    KernelColdRow cold = bench_cold_cache_gemv(best_threads);
    std::cout << std::fixed << std::setprecision(3)
              << "Pool: " << cold.pool_count << " x " << cold.out_dim << "x" << cold.in_dim
              << " (FP32=" << std::setprecision(1) << cold.fp32_pool_mb << " MB, Q8_0=" << cold.q8_pool_mb << " MB)\n"
              << std::setprecision(3)
              << "  NAIVE_FP32 (1t)      : " << cold.naive_ms << " ms\n"
              << "  AVX2_FP32 (" << best_threads << "t)       : " << cold.avx2_ms << " ms | "
              << std::setprecision(2) << cold.avx2_gb_s << " GB/s (" << (cold.naive_ms / cold.avx2_ms) << "x vs Naive)\n"
              << std::setprecision(3)
              << "  AVX2_INT8 Q8_0 (" << best_threads << "t)  : " << cold.int8_ms << " ms | "
              << std::setprecision(2) << cold.int8_gb_s << " GB/s (" << (cold.naive_ms / cold.int8_ms)
              << "x vs Naive, " << (cold.avx2_ms / cold.int8_ms) << "x vs AVX2_FP32)\n";

    // 3. End-to-End Real Model Comparison across NAIVE_FP32 / AVX2_FP32 / AVX2_INT8
    std::cout << "\n=== [3] End-to-End Real 24L Qwen2.5-0.5B-Instruct (p=" << prompt_len << ", n=" << gen_len << ") ===\n";
    std::cout << "Loading FP32 model via mmap: " << fp32_path << "\n";
    auto fp32_model = LlamaModel::load_from_minf(fp32_path, BackendType::AVX2_FP32, false);

    std::vector<EndToEndRow> e2e;
    // Measure NAIVE_FP32 on shorter p=16, n=8 or full? Run full p=128, n=64 (1 run) so apples-to-apples!
    e2e.push_back(bench_model_once(*fp32_model, fp32_path, BackendType::NAIVE_FP32, 1, prompt_len, gen_len, 1));
    e2e.push_back(bench_model_once(*fp32_model, fp32_path, BackendType::AVX2_FP32, best_threads, prompt_len, gen_len, 2));
    e2e.push_back(bench_model_once(*q8_model,   q8_path,   BackendType::AVX2_INT8, best_threads, prompt_len, gen_len, 2));

    std::cout << std::left << std::setw(14) << "Backend"
              << std::setw(10) << "Threads"
              << std::setw(14) << "Weight(MB)"
              << std::setw(16) << "Prefill(tok/s)"
              << std::setw(16) << "Decode(tok/s)"
              << std::setw(14) << "Dec Speedup" << "\n"
              << std::string(84, '-') << "\n";

    const double base_dec = e2e[0].decode_tok_s;
    for (const auto& r : e2e) {
        std::cout << std::fixed << std::setprecision(2)
                  << std::setw(14) << r.backend
                  << std::setw(10) << r.threads
                  << std::setw(14) << r.weight_mb
                  << std::setw(16) << r.prefill_tok_s
                  << std::setw(16) << r.decode_tok_s
                  << std::setw(14) << (r.decode_tok_s / base_dec) << "\n";
    }

    write_json_report(json_path, cold, sweep, best_threads, e2e);
    std::cout << "\nSaved Phase 5 benchmark JSON to " << json_path << "\n";
    return 0;
}
