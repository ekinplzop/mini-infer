#include "mini_infer/kernels.h"
#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"
#include "mini_infer/scheduler.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <vector>

using namespace mini_infer;

namespace {

template <typename Fn>
double measure_ms(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
}

void bench_gemv_kernels() {
    std::cout << "\n=== [1] Kernel Micro-Benchmarks (GEMV: Decode Linear Projection) ===\n";
    std::cout << "OpenMP max threads: " << omp_get_max_threads() << "\n";
    std::cout << std::left
              << std::setw(18) << "Shape (Out x In)"
              << std::setw(14) << "Naive (ms)"
              << std::setw(14) << "AVX2 (ms)"
              << std::setw(14) << "INT8 Q8 (ms)"
              << std::setw(14) << "AVX2 Spd"
              << std::setw(14) << "INT8 Spd"
              << std::setw(14) << "INT8 BW(GB/s)"
              << "\n";
    std::cout << std::string(102, '-') << "\n";

    struct Shape { int32_t out_dim; int32_t in_dim; const char* tag; };
    std::vector<Shape> shapes = {
        {896,  896,  "896x896 (Qwen-0.5B)"},
        {4864, 896,  "4864x896 (Qwen-MLP)"},
        {2048, 2048, "2048x2048 (Llama-1B)"},
        {5632, 2048, "5632x2048 (Llama-MLP)"},
    };

    ArenaAllocator scratch(1024 * 1024);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    for (const auto& s : shapes) {
        const std::size_t w_cnt = static_cast<std::size_t>(s.out_dim) * s.in_dim;
        auto W = make_aligned_array<float>(w_cnt);
        auto x = make_aligned_array<float>(s.in_dim);
        auto y = make_aligned_array<float>(s.out_dim);
        for (std::size_t i = 0; i < w_cnt; ++i) W[i] = dist(rng);
        for (int32_t i = 0; i < s.in_dim; ++i) x[i] = dist(rng);

        QuantizedMatrixQ8 qm = quantize_fp32_to_q8_0(W.get(), s.out_dim, s.in_dim);

        const int iters = (w_cnt > 4000000) ? 40 : 100;
        const int naive_iters = (w_cnt > 4000000) ? 10 : 25;

        double ms_naive = measure_ms(3, naive_iters, [&]() {
            gemv_fp32_naive(y.get(), W.get(), x.get(), s.out_dim, s.in_dim);
        });
        double ms_avx2 = measure_ms(10, iters, [&]() {
            gemv_fp32_avx2(y.get(), W.get(), x.get(), s.out_dim, s.in_dim);
        });
        double ms_int8 = measure_ms(10, iters, [&]() {
            scratch.reset();
            gemv_q8_0_avx2(y.get(), qm, x.get(), &scratch);
        });

        double int8_gb_s = (static_cast<double>(qm.memory_bytes()) / 1e9) / (ms_int8 / 1000.0);

        std::cout << std::fixed << std::setprecision(3)
                  << std::setw(18) << (std::to_string(s.out_dim) + "x" + std::to_string(s.in_dim))
                  << std::setw(14) << ms_naive
                  << std::setw(14) << ms_avx2
                  << std::setw(14) << ms_int8
                  << std::setprecision(2)
                  << std::setw(14) << (std::to_string(static_cast<int>(std::round(ms_naive / ms_avx2 * 100)) / 100.0).substr(0,5) + "x")
                  << std::setw(14) << (std::to_string(static_cast<int>(std::round(ms_naive / ms_int8 * 100)) / 100.0).substr(0,5) + "x")
                  << std::setw(14) << int8_gb_s
                  << "\n";
    }
}

void bench_paged_kv_cache() {
    std::cout << "\n=== [2] PagedAttention KV Cache Memory Efficiency (100 Concurrent Seqs, max_seq=2048) ===\n";
    ModelConfig cfg;
    cfg.dim = 896;
    cfg.n_layers = 12;
    cfg.n_heads = 14;
    cfg.n_kv_heads = 2; // Qwen2.5-0.5B GQA
    cfg.max_seq_len = 2048;
    cfg.kv_block_size = 16;

    const int32_t num_seqs = 100;
    const int32_t shared_prompt_len = 256; // 16 full blocks shared across all requests
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int32_t> extra_dist(16, 640);

    std::vector<int32_t> extra_lens(num_seqs);
    for (int32_t i = 0; i < num_seqs; ++i) {
        extra_lens[i] = extra_dist(rng);
    }

    // Mode A: Paged without prefix sharing
    PagedKVCacheManager kv_paged(cfg, 8192);
    for (int32_t i = 0; i < num_seqs; ++i) {
        kv_paged.allocate_sequence(i);
        const int32_t total = shared_prompt_len + extra_lens[i];
        for (int32_t t = 0; t < total; ++t) {
            int32_t blk = -1, off = 0;
            kv_paged.append_token_slot(i, blk, off);
        }
    }
    KVTelemetry t_paged = kv_paged.telemetry();

    // Mode B: Paged WITH Copy-on-Write Prefix Sharing (shared 256-token system prompt)
    PagedKVCacheManager kv_shared(cfg, 8192);
    kv_shared.allocate_sequence(0);
    for (int32_t t = 0; t < shared_prompt_len; ++t) {
        int32_t blk = -1, off = 0;
        kv_shared.append_token_slot(0, blk, off);
    }
    for (int32_t i = 1; i <= num_seqs; ++i) {
        kv_shared.fork_sequence(0, i);
        for (int32_t t = 0; t < extra_lens[i - 1]; ++t) {
            int32_t blk = -1, off = 0;
            kv_shared.append_token_slot(i, blk, off);
        }
    }
    kv_shared.free_sequence(0);
    KVTelemetry t_shared = kv_shared.telemetry();

    const double contig_mb = static_cast<double>(t_paged.contiguous_worst_case_bytes) / (1024.0 * 1024.0);
    const double paged_mb  = static_cast<double>(t_paged.allocated_bytes) / (1024.0 * 1024.0);
    const double shared_mb = static_cast<double>(t_shared.allocated_bytes) / (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(2)
              << "Contiguous Pre-Alloc (Worst Case) : " << contig_mb << " MB\n"
              << "Paged KV Cache (block=16)         : " << paged_mb  << " MB (saving "
              << ((1.0 - paged_mb / contig_mb) * 100.0) << "%, util=" << (t_paged.memory_utilization * 100.0) << "%)\n"
              << "Paged + CoW Prefix Sharing (256t) : " << shared_mb << " MB (saving "
              << ((1.0 - shared_mb / contig_mb) * 100.0) << "%, CoW copies=" << t_shared.cow_copies << ")\n";
}

void bench_continuous_batching() {
    std::cout << "\n=== [3] Continuous Batching vs Static Batching (Mixed Short/Long Workload) ===\n";
    ModelConfig cfg;
    cfg.dim = 512;
    cfg.hidden_dim = 1536;
    cfg.n_layers = 4;
    cfg.n_heads = 8;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 2048;
    cfg.max_seq_len = 256;
    cfg.kv_block_size = 16;

    auto model = LlamaModel::create_synthetic(cfg, 77, BackendType::AVX2_INT8, true);
    Sampler sampler(SamplerConfig{0.0f, 40, 0.9f, 42});

    // 24 heterogeneous requests: mix of short (4-8 tok) and long (48-64 tok) outputs
    std::mt19937 rng(99);
    std::vector<InferenceRequest> workload;
    for (int32_t i = 0; i < 24; ++i) {
        InferenceRequest r;
        r.req_id = i + 1;
        const int32_t plen = (i % 4 == 0) ? 32 : 12;
        r.prompt_tokens.assign(plen, (i % 100) + 1);
        // 75% short requests (6 tokens), 25% long requests (64 tokens) -> severe head-of-line blocking in static batching
        r.max_new_tokens = (i % 4 == 0) ? 64 : 6;
        workload.push_back(std::move(r));
    }

    const int32_t batch_size = 8;
    PagedKVCacheManager kv_static(cfg, 512);
    BatchRunMetrics static_m = run_static_batch_baseline(workload, batch_size, *model, kv_static, sampler);

    PagedKVCacheManager kv_cont(cfg, 512);
    ContinuousBatchScheduler sched(batch_size);
    BatchRunMetrics cont_m = sched.run_all(workload, *model, kv_cont, sampler);

    std::cout << std::fixed << std::setprecision(2)
              << "Static Batching (bs=8)     : " << static_m.elapsed_ms << " ms | "
              << static_m.throughput_tok_s << " tok/s | avg_TTFT=" << static_m.avg_ttft_ms
              << " ms | avg_lat=" << static_m.avg_latency_ms << " ms\n"
              << "Continuous Batching (bs=8) : " << cont_m.elapsed_ms << " ms | "
              << cont_m.throughput_tok_s << " tok/s | avg_TTFT=" << cont_m.avg_ttft_ms
              << " ms | avg_lat=" << cont_m.avg_latency_ms << " ms\n"
              << "Throughput Speedup         : " << (cont_m.throughput_tok_s / static_m.throughput_tok_s)
              << "x | Avg Latency Reduction: "
              << ((1.0 - cont_m.avg_latency_ms / static_m.avg_latency_ms) * 100.0) << "%\n";
}

void bench_end_to_end_llm() {
    std::cout << "\n=== [4] End-to-End Transformer Decode Benchmark (Qwen2.5-0.5B Width: dim=896, hidden=4864, 12L) ===\n";
    ModelConfig cfg;
    cfg.dim = 896;
    cfg.hidden_dim = 4864;
    cfg.n_layers = 12;
    cfg.n_heads = 14;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 8192;
    cfg.max_seq_len = 256;
    cfg.kv_block_size = 16;

    auto model = LlamaModel::create_synthetic(cfg, 2027, BackendType::AVX2_FP32, true);
    std::vector<float> logits(cfg.vocab_size);
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};

    const double fp32_mb = static_cast<double>(model->weight_fp32_bytes()) / (1024.0 * 1024.0);
    const double int8_mb = static_cast<double>(model->weight_int8_bytes()) / (1024.0 * 1024.0);
    std::cout << std::fixed << std::setprecision(2)
              << "Model Weights: FP32=" << fp32_mb << " MB -> INT8 Q8_0=" << int8_mb
              << " MB (" << (fp32_mb / int8_mb) << "x memory reduction)\n";

    auto run_backend = [&](BackendType bt, int32_t gen_tokens) -> double {
        model->set_backend(bt);
        PagedKVCacheManager kv(cfg, 32);
        kv.allocate_sequence(0);
        model->forward_prefill(0, prompt, 0, kv, logits.data());

        int32_t tok = 10;
        // Warmup 2 tokens
        model->forward_token(0, tok, static_cast<int32_t>(prompt.size()), kv, logits.data());
        model->forward_token(0, tok, static_cast<int32_t>(prompt.size()) + 1, kv, logits.data());

        const int32_t start_pos = static_cast<int32_t>(prompt.size()) + 2;
        const auto t0 = std::chrono::steady_clock::now();
        for (int32_t i = 0; i < gen_tokens; ++i) {
            model->forward_token(0, tok, start_pos + i, kv, logits.data());
        }
        const auto t1 = std::chrono::steady_clock::now();
        kv.free_sequence(0);
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return static_cast<double>(gen_tokens) * 1000.0 / ms;
    };

    const double tok_s_naive = run_backend(BackendType::NAIVE_FP32, 6);
    const double tok_s_avx2  = run_backend(BackendType::AVX2_FP32, 32);
    const double tok_s_int8  = run_backend(BackendType::AVX2_INT8, 32);

    std::cout << std::fixed << std::setprecision(2)
              << "NAIVE_FP32       : " << tok_s_naive << " tok/s (1.00x)\n"
              << "AVX2_FP32 + OMP  : " << tok_s_avx2  << " tok/s (" << (tok_s_avx2 / tok_s_naive) << "x vs Naive)\n"
              << "AVX2_INT8 (Q8_0) : " << tok_s_int8  << " tok/s (" << (tok_s_int8 / tok_s_naive) << "x vs Naive, "
              << (tok_s_int8 / tok_s_avx2) << "x vs AVX2_FP32)\n";
}

} // namespace

int main() {
    std::cout << "=====================================================================\n";
    std::cout << "mini-infer Hardware Benchmark Suite\n";
    std::cout << "=====================================================================\n";

    bench_gemv_kernels();
    bench_paged_kv_cache();
    bench_continuous_batching();
    bench_end_to_end_llm();

    return 0;
}
