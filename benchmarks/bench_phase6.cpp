#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"
#include "mini_infer/scheduler.h"
#include "mini_infer/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace mini_infer;

namespace {

struct Phase6Args {
    std::string model_q8_path = "models/qwen2.5-0.5b-instruct-q8_0.minf";
    std::string model_fp32_path;
    std::string out_json_path = "build/bench_phase6.json";
    int32_t threads = 0; // 0 = auto-tune across {4, 6, 8, 12}
    int32_t ctx = 128;
    int32_t steps = 64;
    bool skip_bench = false;
    bool bench_b8 = false;
};

Phase6Args parse_args(int argc, char** argv) {
    Phase6Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model-q8" && i + 1 < argc) {
            args.model_q8_path = argv[++i];
        } else if (a == "--model-fp32" && i + 1 < argc) {
            args.model_fp32_path = argv[++i];
        } else if (a == "--out" && i + 1 < argc) {
            args.out_json_path = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            args.threads = std::stoi(argv[++i]);
        } else if (a == "--ctx" && i + 1 < argc) {
            args.ctx = std::stoi(argv[++i]);
        } else if (a == "--steps" && i + 1 < argc) {
            args.steps = std::stoi(argv[++i]);
        } else if (a == "--skip-bench") {
            args.skip_bench = true;
        } else if (a == "--bench-b8") {
            args.bench_b8 = true;
        }
    }
    return args;
}

std::vector<int32_t> encode_chatml(
    const Tokenizer& tok,
    const std::string& sys_prompt,
    const std::string& user_prompt) {
    const std::string full =
        "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n"
        "<|im_start|>user\n" + user_prompt + "<|im_end|>\n"
        "<|im_start|>assistant\n";
    return tok.encode(full);
}

std::vector<int32_t> run_serial_greedy(
    LlamaModel& model,
    const InferenceRequest& req,
    int32_t kv_blocks = 32) {
    PagedKVCacheManager kv(model.config(), kv_blocks);
    Sampler greedy(SamplerConfig{0.0f, 0, 1.0f, 42});
    std::vector<float> logits(model.config().vocab_size);
    std::vector<int32_t> out;

    if (!kv.allocate_sequence(1)) {
        return out;
    }
    if (!model.forward_prefill(1, req.prompt_tokens, 0, kv, logits.data())) {
        kv.free_sequence(1);
        return out;
    }
    int32_t next_tok = greedy.sample(logits.data(), model.config().vocab_size);
    out.push_back(next_tok);

    while (static_cast<int32_t>(out.size()) < req.max_new_tokens &&
           !(req.eos_token_id >= 0 && next_tok == req.eos_token_id)) {
        const int32_t pos = static_cast<int32_t>(req.prompt_tokens.size() + out.size()) - 1;
        if (!model.forward_token(1, next_tok, pos, kv, logits.data())) {
            break;
        }
        next_tok = greedy.sample(logits.data(), model.config().vocab_size);
        out.push_back(next_tok);
    }
    kv.free_sequence(1);
    return out;
}

struct Gate1Result {
    bool passed = false;
    int32_t total_requests = 0;
    int32_t exact_matches = 0;
    int32_t total_preemptions = 0;
    int32_t cow_copies = 0;
    int32_t peak_saved_blocks = 0;
    double peak_physical_utilization = 0.0;
    bool zero_leaks = false;
};

Gate1Result run_gate1_parity(LlamaModel& model, const std::string& label) {
    std::cout << "\n[Gate 1] Running N=10 heterogeneous concurrency parity (" << label << ")...\n";
    const Tokenizer& tok = model.tokenizer();
    const int32_t eos = 151645; // Qwen2.5 <|im_end|>

    // Shared system prefix (~150 tokens, intentionally non-multiple of 16 to trigger CoW on partial tail block)
    const std::string shared_sys =
        "You are MiniInfer, an expert systems and compiler assistant specializing in C++20, "
        "SIMD AVX2/FMA vectorization, OpenMP cache tiling, PagedAttention KV-cache block allocation, "
        "Copy-on-Write prefix sharing, continuous iteration-level batching, and hardware-conscious "
        "Transformer inference. Always answer concisely, accurately, and deterministically. "
        "Follow engineering first principles and verify every numerical claim carefully.";
    const std::string sys_header = "<|im_start|>system\n" + shared_sys + "<|im_end|>\n<|im_start|>user\n";
    std::vector<int32_t> shared_prefix = tok.encode(sys_header);

    std::vector<std::string> shared_users = {
        "Summarize PagedAttention in one sentence.<|im_end|>\n<|im_start|>assistant\n",
        "Write a C++ function returning a+b.<|im_end|>\n<|im_start|>assistant\n",
        "用一句话解释什么是注意力机制。<|im_end|>\n<|im_start|>assistant\n",
        "List 3 primary colors.<|im_end|>\n<|im_start|>assistant\n"
    };

    std::vector<std::string> standalone_prompts = {
        "What is 2 + 2?",
        "Write a haiku about fast C++ code.",
        "Explain CPU L3 cache in 2 sentences.",
        "把“今天天气真好”翻译成英文。",
        "Name the capital city of France and Japan.",
        "What is the time complexity of binary search on a sorted array of N elements, and why is it cache-friendly or unfriendly?"
    };
    std::vector<int32_t> standalone_max_gen = {8, 16, 12, 10, 8, 22};

    std::vector<InferenceRequest> reqs;
    for (int i = 0; i < 4; ++i) {
        InferenceRequest r;
        r.req_id = i + 1;
        std::vector<int32_t> tail = tok.encode(shared_users[i]);
        r.prompt_tokens = shared_prefix;
        r.prompt_tokens.insert(r.prompt_tokens.end(), tail.begin(), tail.end());
        r.max_new_tokens = 12 + (i % 2) * 4;
        r.eos_token_id = eos;
        reqs.push_back(std::move(r));
    }
    for (int i = 0; i < 6; ++i) {
        InferenceRequest r;
        r.req_id = 5 + i;
        r.prompt_tokens = encode_chatml(tok, "You are concise.", standalone_prompts[i]);
        r.max_new_tokens = standalone_max_gen[i];
        r.eos_token_id = eos;
        reqs.push_back(std::move(r));
    }

    // Standalone serial greedy reference
    std::vector<std::vector<int32_t>> ref_outputs(reqs.size());
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        ref_outputs[i] = run_serial_greedy(model, reqs[i], 32);
    }

    // Concurrent execution under tight KV budget forcing Prefix Sharing + CoW + Preemption + Batched Decode.
    // Shared prefix is ~91 tokens (6 blocks). Leaving 7 dynamic blocks guarantees every single request fits
    // individually (max <= 5 blocks) while 4 concurrent requests exceed capacity and force preemption.
    const int32_t prefix_blocks = (static_cast<int32_t>(shared_prefix.size()) + 15) / 16;
    const int32_t tight_blocks = prefix_blocks + 7;
    PagedKVCacheManager kv(model.config(), tight_blocks);
    ContinuousBatchScheduler sched(4);
    const bool reg_ok = sched.register_shared_prefix(shared_prefix, model, kv, -1);

    Sampler greedy(SamplerConfig{0.0f, 0, 1.0f, 42});
    BatchRunMetrics m = sched.run_all(reqs, model, kv, greedy);
    const int32_t cow_cnt = kv.cow_copy_count();
    sched.clear_shared_prefix(kv);

    std::unordered_map<int32_t, std::vector<int32_t>> actual_map;
    for (const auto& f : sched.finished_requests()) {
        actual_map[f.req_id] = f.generated_tokens;
    }

    int32_t matches = 0;
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const auto& actual = actual_map[reqs[i].req_id];
        const bool ok = (actual == ref_outputs[i]) && !actual.empty();
        if (ok) {
            ++matches;
        } else {
            std::cout << "  [MISMATCH] req_id=" << reqs[i].req_id
                      << " ref_len=" << ref_outputs[i].size()
                      << " act_len=" << actual.size() << "\n";
        }
    }

    Gate1Result res;
    res.total_requests = static_cast<int32_t>(reqs.size());
    res.exact_matches = matches;
    res.total_preemptions = m.total_preemptions;
    res.cow_copies = cow_cnt;
    res.peak_saved_blocks = m.peak_saved_blocks;
    res.peak_physical_utilization = m.peak_physical_utilization;
    res.zero_leaks = (kv.free_blocks() == kv.total_blocks());
    res.passed = reg_ok &&
                 (matches == res.total_requests) &&
                 res.zero_leaks &&
                 (m.peak_physical_utilization <= 1.0) &&
                 (m.total_preemptions > 0) &&
                 (m.peak_saved_blocks > 0) &&
                 (cow_cnt > 0);

    std::cout << "  shared_prefix_len=" << shared_prefix.size()
              << " exact_matches=" << res.exact_matches << "/" << res.total_requests
              << " preemptions=" << res.total_preemptions
              << " cow_copies=" << res.cow_copies
              << " peak_saved_blocks=" << res.peak_saved_blocks
              << " peak_phys_util=" << std::fixed << std::setprecision(4) << res.peak_physical_utilization
              << " zero_leaks=" << (res.zero_leaks ? "true" : "false")
              << " => " << (res.passed ? "PASS" : "FAIL") << std::endl;
    return res;
}

struct BatchScaleRow {
    int32_t batch_size = 1;
    double serial_tok_s = 0.0;
    double batched_tok_s = 0.0;
    double speedup = 1.0;
    double serial_step_ms = 0.0;
    double batched_step_ms = 0.0;
};

double measure_batch_decode_ms(
    LlamaModel& model,
    int32_t B,
    int32_t ctx_len,
    int32_t steps,
    bool batched_gemm) {
    const int32_t blocks_per_seq = (ctx_len + steps + 15) / 16 + 1;
    PagedKVCacheManager kv(model.config(), std::max(64, B * blocks_per_seq + 8));
    std::vector<float> logits(static_cast<std::size_t>(B) * model.config().vocab_size);
    std::vector<int32_t> prompt(ctx_len, 760);

    // Prefill seq 0 once, then fork full blocks across B sequences for independent decode slots
    kv.allocate_sequence(0);
    model.forward_prefill(0, prompt, 0, kv, logits.data());
    std::vector<int32_t> seq_ids(B);
    std::vector<int32_t> tokens(B, 100);
    std::vector<int32_t> pos(B, ctx_len);
    seq_ids[0] = 0;
    for (int32_t b = 1; b < B; ++b) {
        kv.fork_sequence(0, b);
        seq_ids[b] = b;
    }

    // Warmup 2 steps (also allocates private decode blocks beyond 128 tokens)
    for (int32_t w = 0; w < 2; ++w) {
        if (batched_gemm) {
            model.forward_batch_decode(seq_ids, tokens, pos, kv, logits.data());
        } else {
            for (int32_t b = 0; b < B; ++b) {
                model.forward_token(seq_ids[b], tokens[b], pos[b], kv, logits.data());
            }
        }
        for (int32_t b = 0; b < B; ++b) {
            pos[b] += 1;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t s = 0; s < steps; ++s) {
        if (batched_gemm) {
            model.forward_batch_decode(seq_ids, tokens, pos, kv, logits.data());
        } else {
            for (int32_t b = 0; b < B; ++b) {
                model.forward_token(seq_ids[b], tokens[b], pos[b], kv, logits.data());
            }
        }
        for (int32_t b = 0; b < B; ++b) {
            pos[b] += 1;
        }
    }
    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return total_ms / steps;
}

} // namespace

int main(int argc, char** argv) {
    Phase6Args args = parse_args(argc, argv);
    mini_infer::set_num_threads(args.threads > 0 ? args.threads : 6);

    if (!std::filesystem::exists(args.model_q8_path)) {
        std::cerr << "Model file not found: " << args.model_q8_path << "\n";
        return 1;
    }

    std::cout << "Loading Q8_0 model from " << args.model_q8_path << "..." << std::endl;
    auto model_q8 = LlamaModel::load_from_minf(args.model_q8_path, BackendType::AVX2_INT8, true);

    if (args.bench_b8) {
        const int32_t th = (args.threads > 0) ? args.threads : 4;
        mini_infer::set_num_threads(th);
        const double ms_b1 = measure_batch_decode_ms(*model_q8, 1, args.ctx, args.steps, true);
        const double ms_b8 = measure_batch_decode_ms(*model_q8, 8, args.ctx, args.steps, true);
        const double tok_b1 = 1000.0 / ms_b1;
        const double tok_b8 = 8.0 * 1000.0 / ms_b8;
        std::cout << std::fixed << std::setprecision(2)
                  << "[bench-b8] threads=" << th
                  << " p=" << args.ctx << " n=" << args.steps
                  << " | B=1: " << tok_b1 << " tok/s (" << ms_b1 << " ms/step)"
                  << " | B=8: " << tok_b8 << " tok/s (" << ms_b8 << " ms/step)"
                  << " | scaling=" << (tok_b8 / tok_b1) << "x\n";
        return 0;
    }

    const Gate1Result g1_q8 = run_gate1_parity(*model_q8, "Qwen2.5-0.5B-Instruct Q8_0");

    Gate1Result g1_fp32{};
    bool has_fp32_g1 = false;
    if (!args.model_fp32_path.empty() && std::filesystem::exists(args.model_fp32_path)) {
        std::cout << "Loading FP32 model from " << args.model_fp32_path << "..." << std::endl;
        auto model_fp32 = LlamaModel::load_from_minf(args.model_fp32_path, BackendType::AVX2_FP32, false);
        g1_fp32 = run_gate1_parity(*model_fp32, "Qwen2.5-0.5B-Instruct FP32");
        has_fp32_g1 = true;
    }

    if (args.skip_bench) {
        return (g1_q8.passed && (!has_fp32_g1 || g1_fp32.passed)) ? 0 : 2;
    }

    // Thread tuning for batched decode (same optimal thread count used across serial & batched baselines)
    int32_t opt_threads = args.threads;
    std::vector<std::pair<int32_t, double>> thread_sweep;
    if (opt_threads <= 0) {
        std::cout << "\n[Thread Sweep] Benchmarking B=8 decode across thread counts..." << std::endl;
        double best_tok_s = -1.0;
        for (int32_t th : {4, 6, 8, 12}) {
            mini_infer::set_num_threads(th);
            const double ms = measure_batch_decode_ms(*model_q8, 8, 128, 10, true);
            const double tok_s = 8.0 * 1000.0 / ms;
            thread_sweep.emplace_back(th, tok_s);
            std::cout << "  threads=" << th << " -> B=8 batched decode=" << std::fixed << std::setprecision(2)
                      << tok_s << " tok/s (" << ms << " ms/step)" << std::endl;
            if (tok_s > best_tok_s) {
                best_tok_s = tok_s;
                opt_threads = th;
            }
        }
    }
    mini_infer::set_num_threads(opt_threads);
    std::cout << "Using threads=" << opt_threads << " for Gate 2-4 benchmarks." << std::endl;

    // Gate 2A: Batch scaling B = {1, 2, 4, 8, 16} (Batched GEMM vs Serial GEMV loop)
    std::cout << "\n[Gate 2A] Batched Decode scaling B = 1, 2, 4, 8, 16 (ctx=128)...\n";
    std::vector<BatchScaleRow> scale_rows;
    const int32_t kDecodeSteps = 12;
    for (int32_t B : {1, 2, 4, 8, 16}) {
        const double ser_ms = measure_batch_decode_ms(*model_q8, B, 128, kDecodeSteps, false);
        const double bat_ms = (B == 1) ? ser_ms : measure_batch_decode_ms(*model_q8, B, 128, kDecodeSteps, true);
        BatchScaleRow r;
        r.batch_size = B;
        r.serial_step_ms = ser_ms;
        r.batched_step_ms = bat_ms;
        r.serial_tok_s = B * 1000.0 / ser_ms;
        r.batched_tok_s = B * 1000.0 / bat_ms;
        r.speedup = r.batched_tok_s / r.serial_tok_s;
        scale_rows.push_back(r);
        std::cout << "  B=" << std::setw(2) << B
                  << " | serial=" << std::setw(7) << std::fixed << std::setprecision(2) << r.serial_tok_s << " tok/s"
                  << " | batched=" << std::setw(7) << r.batched_tok_s << " tok/s"
                  << " | speedup=" << std::setprecision(2) << r.speedup << "x\n";
    }

    // Gate 2B: Continuous Batching vs Static Batching on mixed short/long workload
    std::cout << "\n[Gate 2B] Continuous vs Static Batching (12 mixed requests: 8 short, 4 long)...\n";
    std::vector<InferenceRequest> mixed_reqs;
    {
        const Tokenizer& tok = model_q8->tokenizer();
        for (int i = 0; i < 12; ++i) {
            InferenceRequest r;
            r.req_id = 100 + i;
            const bool is_long = (i == 0 || i == 3 || i == 5 || i == 9);
            const std::string q = is_long
                ? "Explain step-by-step how CPU cache hierarchy (L1, L2, L3, DRAM bandwidth) affects quantized Transformer inference latency and throughput."
                : "What is 3 * 7?";
            r.prompt_tokens = encode_chatml(tok, "Be concise.", q);
            r.max_new_tokens = is_long ? 40 : 6;
            r.eos_token_id = -1; // measure deterministic fixed length head-of-line difference
            mixed_reqs.push_back(std::move(r));
        }
    }
    Sampler bench_sampler(SamplerConfig{0.0f, 0, 1.0f, 42});
    PagedKVCacheManager kv_sb(model_q8->config(), 256);
    const BatchRunMetrics sb_metrics = run_static_batch_baseline(mixed_reqs, 4, *model_q8, kv_sb, bench_sampler);
    PagedKVCacheManager kv_cb(model_q8->config(), 256);
    ContinuousBatchScheduler cb_sched(4);
    const BatchRunMetrics cb_metrics = cb_sched.run_all(mixed_reqs, *model_q8, kv_cb, bench_sampler);

    std::cout << "  Static Batch (bs=4):     throughput=" << std::fixed << std::setprecision(2)
              << sb_metrics.throughput_tok_s << " tok/s | avg_ttft=" << sb_metrics.avg_ttft_ms
              << " ms | steps=" << sb_metrics.total_steps << "\n";
    std::cout << "  Continuous Batch (bs=4): throughput=" << cb_metrics.throughput_tok_s
              << " tok/s | avg_ttft=" << cb_metrics.avg_ttft_ms
              << " ms | steps=" << cb_metrics.total_steps << "\n";

    // Gate 3: Fixed 64 MB KV budget concurrency capacity multiplier (Paged vs contiguous max_seq_len)
    std::cout << "\n[Gate 3] Fixed 64 MB KV budget concurrency test...\n";
    constexpr std::size_t kBudgetBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr int32_t kBaselineCtxLen = 2048;
    const std::size_t bytes_per_token =
        static_cast<std::size_t>(model_q8->config().n_layers) * 2 * model_q8->config().kv_dim() * sizeof(float);
    const std::size_t block_bytes = 16ULL * bytes_per_token;
    const int32_t blocks_in_64mb = static_cast<int32_t>(kBudgetBytes / block_bytes); // 170 blocks = 63.75 MiB <= 64 MiB
    const std::size_t contiguous_seq_bytes = static_cast<std::size_t>(kBaselineCtxLen) * bytes_per_token;
    const int32_t contiguous_max_concurrency = static_cast<int32_t>(kBudgetBytes / contiguous_seq_bytes);

    constexpr int32_t kPagedTargetConcurrency = 16;
    std::vector<InferenceRequest> cap_reqs;
    for (int i = 0; i < kPagedTargetConcurrency; ++i) {
        InferenceRequest r;
        r.req_id = 500 + i;
        r.prompt_tokens.assign(64, 760 + (i % 10));
        r.max_new_tokens = 64; // 64 + 64 = 128 tokens = 8 blocks/req -> 16 * 8 = 128 blocks <= 170
        r.eos_token_id = -1;
        cap_reqs.push_back(std::move(r));
    }
    PagedKVCacheManager kv_64mb(model_q8->config(), blocks_in_64mb);
    ContinuousBatchScheduler cap_sched(kPagedTargetConcurrency);
    const BatchRunMetrics cap_metrics = cap_sched.run_all(cap_reqs, *model_q8, kv_64mb, bench_sampler);
    const double cap_multiplier = static_cast<double>(kPagedTargetConcurrency) /
        static_cast<double>(std::max<int32_t>(1, contiguous_max_concurrency));

    std::cout << "  64 MB KV budget: contiguous(ctx=2048)=" << contiguous_max_concurrency
              << " concurrent req | Paged(block=16)=" << kPagedTargetConcurrency
              << " concurrent req (" << cap_multiplier << "x)"
              << " | peak_blocks=" << cap_metrics.peak_used_blocks << "/" << blocks_in_64mb
              << " | peak_phys_util=" << std::setprecision(4) << cap_metrics.peak_physical_utilization
              << " | preemptions=" << cap_metrics.total_preemptions << "\n";

    // Gate 4: Prefix Sharing + CoW savings on real shared System Prompt (128-256 tokens) across 8 queries
    std::cout << "\n[Gate 4] Shared System Prompt Prefix Sharing + CoW (8 queries)..." << std::endl;
    const std::string long_sys =
        "You are MiniInfer-Pro, a deterministic systems engineering assistant deployed on local edge hardware. "
        "Your mission is to answer technical questions about transformer architectures, quantized matrix multiplication, "
        "AVX2/FMA instruction scheduling, NUMA-aware memory allocation, PagedAttention block tables, "
        "copy-on-write fork semantics for multi-tenant system prompt caching, and continuous iteration-level "
        "request scheduling. When analyzing kernels, consider DRAM bandwidth saturation, L1/L2 cache line occupancy, "
        "OpenMP barrier overhead across hybrid P-core and E-core CPU topologies, zero-heap-allocation decode arenas, "
        "and strict floating-point reproducibility. Always obey hardware constraints, verify memory conservation "
        "invariants so physical utilization never exceeds 100%, emit precise telemetry, never fabricate benchmark numbers, and keep all "
        "explanations concise, accurate, and grounded in observable system metrics and engineering first principles.";
    const std::string long_sys_hdr = "<|im_start|>system\n" + long_sys + "<|im_end|>\n<|im_start|>user\n";
    const std::vector<int32_t> long_prefix = model_q8->tokenizer().encode(long_sys_hdr);
    std::vector<std::string> g4_users = {
        "What is RMSNorm?<|im_end|>\n<|im_start|>assistant\n",
        "What is SwiGLU?<|im_end|>\n<|im_start|>assistant\n",
        "What is GQA?<|im_end|>\n<|im_start|>assistant\n",
        "What is RoPE?<|im_end|>\n<|im_start|>assistant\n",
        "Why use Q8_0?<|im_end|>\n<|im_start|>assistant\n",
        "Why use AVX2?<|im_end|>\n<|im_start|>assistant\n",
        "Why PagedKV?<|im_end|>\n<|im_start|>assistant\n",
        "Why CoW fork?<|im_end|>\n<|im_start|>assistant\n"
    };
    std::vector<InferenceRequest> g4_reqs;
    for (int i = 0; i < 8; ++i) {
        InferenceRequest r;
        r.req_id = 800 + i;
        std::vector<int32_t> u = model_q8->tokenizer().encode(g4_users[i]);
        r.prompt_tokens = long_prefix;
        r.prompt_tokens.insert(r.prompt_tokens.end(), u.begin(), u.end());
        r.max_new_tokens = 12;
        r.eos_token_id = 151645;
        g4_reqs.push_back(std::move(r));
    }

    PagedKVCacheManager kv_no_ps(model_q8->config(), 256);
    ContinuousBatchScheduler sched_no_ps(8);
    const BatchRunMetrics m_no_ps = sched_no_ps.run_all(g4_reqs, *model_q8, kv_no_ps, bench_sampler);

    PagedKVCacheManager kv_ps(model_q8->config(), 256);
    ContinuousBatchScheduler sched_ps(8);
    sched_ps.register_shared_prefix(long_prefix, *model_q8, kv_ps, -1);
    const BatchRunMetrics m_ps = sched_ps.run_all(g4_reqs, *model_q8, kv_ps, bench_sampler);
    const int32_t g4_cow_copies = kv_ps.cow_copy_count();
    sched_ps.clear_shared_prefix(kv_ps);

    // Check output equivalence between no-prefix-sharing and prefix-sharing runs
    bool g4_parity = (sched_no_ps.finished_requests().size() == sched_ps.finished_requests().size());
    std::unordered_map<int32_t, std::vector<int32_t>> map_no_ps, map_ps;
    for (const auto& f : sched_no_ps.finished_requests()) map_no_ps[f.req_id] = f.generated_tokens;
    for (const auto& f : sched_ps.finished_requests())    map_ps[f.req_id]    = f.generated_tokens;
    for (const auto& r : g4_reqs) {
        if (map_no_ps[r.req_id] != map_ps[r.req_id]) g4_parity = false;
    }

    const int32_t g4_peak_no_sharing = m_no_ps.peak_used_blocks;
    const int32_t g4_peak_with_sharing = m_ps.peak_used_blocks;
    const int32_t g4_net_saved_blocks = std::max<int32_t>(0, g4_peak_no_sharing - g4_peak_with_sharing);
    const int32_t g4_reused_prefix_refs = m_ps.peak_saved_blocks;
    const double kv_mem_saved_pct = (g4_peak_no_sharing > 0)
        ? (100.0 * static_cast<double>(g4_net_saved_blocks) / static_cast<double>(g4_peak_no_sharing))
        : 0.0;
    const double ttft_speedup = (m_ps.avg_ttft_ms > 0.0) ? (m_no_ps.avg_ttft_ms / m_ps.avg_ttft_ms) : 1.0;

    std::cout << "  prefix_tokens=" << long_prefix.size()
              << " | parity=" << (g4_parity ? "PASS" : "FAIL")
              << " | blocks_without_sharing=" << g4_peak_no_sharing
              << " | blocks_with_sharing=" << g4_peak_with_sharing
              << " | net_saved_blocks=" << g4_net_saved_blocks
              << " (" << std::setprecision(2) << kv_mem_saved_pct << "% net KV saved, "
              << g4_reused_prefix_refs << " reused prefix block refs)"
              << " | cow_copies=" << g4_cow_copies
              << " | avg_ttft: " << m_no_ps.avg_ttft_ms << " -> " << m_ps.avg_ttft_ms
              << " ms (" << ttft_speedup << "x)\n";

    // Write JSON report
    std::filesystem::create_directories(std::filesystem::path(args.out_json_path).parent_path());
    std::ofstream jf(args.out_json_path);
    jf << "{\n";
    jf << "  \"model\": \"Qwen2.5-0.5B-Instruct\",\n";
    jf << "  \"quant\": \"Q8_0\",\n";
    jf << "  \"threads\": " << opt_threads << ",\n";
    jf << "  \"gate1_concurrency_parity\": {\n";
    jf << "    \"q8_0_passed\": " << (g1_q8.passed ? "true" : "false") << ",\n";
    jf << "    \"exact_matches\": " << g1_q8.exact_matches << ",\n";
    jf << "    \"total_requests\": " << g1_q8.total_requests << ",\n";
    jf << "    \"total_preemptions\": " << g1_q8.total_preemptions << ",\n";
    jf << "    \"cow_copies\": " << g1_q8.cow_copies << ",\n";
    jf << "    \"peak_saved_blocks\": " << g1_q8.peak_saved_blocks << ",\n";
    jf << "    \"peak_physical_utilization\": " << std::fixed << std::setprecision(6) << g1_q8.peak_physical_utilization << ",\n";
    jf << "    \"zero_leaks\": " << (g1_q8.zero_leaks ? "true" : "false");
    if (has_fp32_g1) {
        jf << ",\n    \"fp32_passed\": " << (g1_fp32.passed ? "true" : "false");
    }
    jf << "\n  },\n";

    jf << "  \"gate2_batch_scaling\": [\n";
    for (std::size_t i = 0; i < scale_rows.size(); ++i) {
        const auto& r = scale_rows[i];
        jf << "    {\"batch_size\": " << r.batch_size
           << ", \"serial_tok_s\": " << std::setprecision(3) << r.serial_tok_s
           << ", \"batched_tok_s\": " << r.batched_tok_s
           << ", \"speedup\": " << r.speedup
           << ", \"serial_step_ms\": " << r.serial_step_ms
           << ", \"batched_step_ms\": " << r.batched_step_ms << "}"
           << (i + 1 < scale_rows.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    jf << "  \"gate2_continuous_vs_static\": {\n";
    jf << "    \"static_throughput_tok_s\": " << std::setprecision(3) << sb_metrics.throughput_tok_s << ",\n";
    jf << "    \"static_avg_ttft_ms\": " << sb_metrics.avg_ttft_ms << ",\n";
    jf << "    \"static_steps\": " << sb_metrics.total_steps << ",\n";
    jf << "    \"continuous_throughput_tok_s\": " << cb_metrics.throughput_tok_s << ",\n";
    jf << "    \"continuous_avg_ttft_ms\": " << cb_metrics.avg_ttft_ms << ",\n";
    jf << "    \"continuous_steps\": " << cb_metrics.total_steps << ",\n";
    jf << "    \"throughput_speedup\": " << (cb_metrics.throughput_tok_s / std::max(1e-9, sb_metrics.throughput_tok_s)) << ",\n";
    jf << "    \"ttft_speedup\": " << (sb_metrics.avg_ttft_ms / std::max(1e-9, cb_metrics.avg_ttft_ms)) << "\n";
    jf << "  },\n";

    jf << "  \"gate3_fixed_memory_capacity\": {\n";
    jf << "    \"budget_bytes\": " << kBudgetBytes << ",\n";
    jf << "    \"bytes_per_token\": " << bytes_per_token << ",\n";
    jf << "    \"bytes_per_block\": " << block_bytes << ",\n";
    jf << "    \"blocks_in_budget\": " << blocks_in_64mb << ",\n";
    jf << "    \"contiguous_ctx_len\": " << kBaselineCtxLen << ",\n";
    jf << "    \"contiguous_max_concurrency\": " << contiguous_max_concurrency << ",\n";
    jf << "    \"paged_concurrent_requests\": " << kPagedTargetConcurrency << ",\n";
    jf << "    \"capacity_multiplier\": " << cap_multiplier << ",\n";
    jf << "    \"peak_used_blocks\": " << cap_metrics.peak_used_blocks << ",\n";
    jf << "    \"peak_physical_utilization\": " << std::setprecision(6) << cap_metrics.peak_physical_utilization << ",\n";
    jf << "    \"preemptions\": " << cap_metrics.total_preemptions << "\n";
    jf << "  },\n";

    jf << "  \"gate4_prefix_sharing\": {\n";
    jf << "    \"parity_passed\": " << (g4_parity ? "true" : "false") << ",\n";
    jf << "    \"shared_prefix_tokens\": " << long_prefix.size() << ",\n";
    jf << "    \"num_queries\": " << g4_reqs.size() << ",\n";
    jf << "    \"peak_blocks_no_sharing\": " << g4_peak_no_sharing << ",\n";
    jf << "    \"peak_blocks_with_sharing\": " << g4_peak_with_sharing << ",\n";
    jf << "    \"saved_blocks\": " << g4_net_saved_blocks << ",\n";
    jf << "    \"net_saved_blocks\": " << g4_net_saved_blocks << ",\n";
    jf << "    \"reused_prefix_block_refs\": " << g4_reused_prefix_refs << ",\n";
    jf << "    \"kv_memory_saved_pct\": " << std::setprecision(3) << kv_mem_saved_pct << ",\n";
    jf << "    \"cow_copies\": " << g4_cow_copies << ",\n";
    jf << "    \"no_sharing_avg_ttft_ms\": " << m_no_ps.avg_ttft_ms << ",\n";
    jf << "    \"sharing_avg_ttft_ms\": " << m_ps.avg_ttft_ms << ",\n";
    jf << "    \"ttft_speedup\": " << ttft_speedup << ",\n";
    jf << "    \"peak_physical_utilization\": " << std::setprecision(6) << m_ps.peak_physical_utilization << "\n";
    jf << "  }\n";
    jf << "}\n";
    jf.close();

    std::cout << "\nSaved Phase 6 benchmark JSON to " << args.out_json_path << "\n";
    const bool all_ok = g1_q8.passed && (!has_fp32_g1 || g1_fp32.passed) && g4_parity &&
                        (cap_metrics.peak_physical_utilization <= 1.0) &&
                        (m_ps.peak_physical_utilization <= 1.0);
    return all_ok ? 0 : 2;
}
