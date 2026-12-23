#include "mini_infer/llama_model.h"
#include "mini_infer/mmap_file.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"
#include "mini_infer/scheduler.h"
#include "mini_infer/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <unordered_map>
#include <vector>

using namespace mini_infer;

namespace {

struct Args {
    std::string model_path = "models/qwen2.5-0.5b-instruct-q8_0.minf";
    std::string out_json   = "build/bench_phase10.json";
    int32_t     threads    = 4;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) {
            a.model_path = argv[++i];
        } else if (s == "--out" && i + 1 < argc) {
            a.out_json = argv[++i];
        } else if (s == "--threads" && i + 1 < argc) {
            a.threads = std::stoi(argv[++i]);
        }
    }
    return a;
}

uint32_t crc32_bitwise_legacy(const uint8_t* data, std::size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(v.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double eval_ppl_with_kv(
    LlamaModel& model,
    const std::vector<int32_t>& tokens,
    KVDType kv_dtype) {
    ModelConfig cfg = model.config();
    cfg.kv_dtype = kv_dtype;
    const int32_t num_blocks = std::max<int32_t>(
        8,
        (static_cast<int32_t>(tokens.size()) + cfg.kv_block_size - 1) / cfg.kv_block_size + 4);
    PagedKVCacheManager kv(cfg, num_blocks);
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

std::vector<int32_t> run_greedy_with_kv(
    LlamaModel& model,
    const std::vector<int32_t>& prompt,
    int32_t max_new,
    KVDType kv_dtype) {
    ModelConfig cfg = model.config();
    cfg.kv_dtype = kv_dtype;
    const int32_t need_blks = ((static_cast<int32_t>(prompt.size()) + max_new) + cfg.kv_block_size - 1) / cfg.kv_block_size + 4;
    PagedKVCacheManager kv(cfg, std::max<int32_t>(8, need_blks));
    Sampler greedy(SamplerConfig{0.0f, 0, 1.0f, 42});
    std::vector<float> logits(cfg.vocab_size);
    std::vector<int32_t> out;
    kv.allocate_sequence(0);
    model.forward_prefill(0, prompt, 0, kv, logits.data());
    int32_t tok = greedy.sample(logits.data(), cfg.vocab_size);
    out.push_back(tok);
    for (int32_t s = 1; s < max_new; ++s) {
        model.forward_token(0, tok, static_cast<int32_t>(prompt.size()) + s - 1, kv, logits.data());
        tok = greedy.sample(logits.data(), cfg.vocab_size);
        out.push_back(tok);
    }
    kv.free_sequence(0);
    return out;
}

int32_t count_max_concurrent_seqs(const ModelConfig& cfg, KVDType dtype, std::size_t budget_bytes, int32_t seq_tokens) {
    ModelConfig kc = cfg;
    kc.kv_dtype = dtype;
    const std::size_t blk_bytes = static_cast<std::size_t>(kc.n_layers) * 2 * kc.kv_block_size * kc.kv_dim() *
                                  (dtype == KVDType::FP16 ? 2 : 4);
    const int32_t total_blocks = static_cast<int32_t>(budget_bytes / blk_bytes);
    PagedKVCacheManager kv(kc, total_blocks);
    int32_t count = 0;
    while (true) {
        const int32_t id = count + 1;
        const int32_t need = (seq_tokens + kc.kv_block_size - 1) / kc.kv_block_size;
        if (!kv.can_allocate_blocks(need)) {
            break;
        }
        kv.allocate_sequence(id);
        for (int32_t t = 0; t < seq_tokens; ++t) {
            int32_t b = -1, o = 0;
            if (!kv.append_token_slot(id, b, o)) {
                kv.free_sequence(id);
                goto done;
            }
        }
        count++;
    }
done:
    const double util = kv.telemetry().physical_utilization;
    for (int32_t id = 1; id <= count; ++id) kv.free_sequence(id);
    if (util > 1.0 + 1e-9 || kv.used_blocks() != 0) {
        throw std::runtime_error("KV conservation violated during capacity benchmark");
    }
    return count;
}

} // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    if (args.threads > 0) {
        mini_infer::set_num_threads(args.threads);
    }

    std::cout << "[phase10] Model: " << args.model_path << " | threads=" << args.threads << "\n";

    // ---------------------------------------------------------
    // 4. CRC32 table lookup vs legacy bitwise loop on full .minf (warm page cache first for apples-to-apples compute timing)
    // ---------------------------------------------------------
    std::cout << "\n[Bench 4] CRC32 lookup table vs legacy bitwise (--inspect)...\n";
    {
        // Warm mmap pages so disk read latency does not skew the first CRC pass
        MMapFile mm_warm(args.model_path);
        volatile uint8_t sink = 0;
        for (std::size_t off = 0; off < mm_warm.size(); off += 4096) {
            sink ^= mm_warm.data()[off];
        }
        (void)sink;
    }
    const auto t_crc_tbl0 = std::chrono::steady_clock::now();
    const MinfInspectReport rep = LlamaModel::inspect_minf_v2(args.model_path);
    const auto t_crc_tbl1 = std::chrono::steady_clock::now();
    const double crc_table_ms = std::chrono::duration<double, std::milli>(t_crc_tbl1 - t_crc_tbl0).count();

    double crc_bitwise_ms = 0.0;
    std::size_t crc_exact_matches = 0;
    {
        MMapFile mm(args.model_path);
        const auto t_bw0 = std::chrono::steady_clock::now();
        for (const auto& t : rep.tensors) {
            const uint32_t ref_crc = crc32_bitwise_legacy(mm.data() + t.offset, static_cast<std::size_t>(t.nbytes));
            if (ref_crc == t.crc32_computed && ref_crc == t.crc32_header) {
                crc_exact_matches++;
            }
        }
        const auto t_bw1 = std::chrono::steady_clock::now();
        crc_bitwise_ms = std::chrono::duration<double, std::milli>(t_bw1 - t_bw0).count();
    }
    const double crc_speedup = (crc_table_ms > 0.0) ? (crc_bitwise_ms / crc_table_ms) : 0.0;
    std::cout << std::fixed << std::setprecision(2)
              << "  tensors=" << rep.tensors.size()
              << " bit_exact=" << crc_exact_matches << "/" << rep.tensors.size()
              << " bitwise_ms=" << crc_bitwise_ms
              << " table_ms=" << crc_table_ms
              << " speedup=" << crc_speedup << "x\n";

    auto model = LlamaModel::load_from_minf(args.model_path, BackendType::AVX2_INT8, true);
    const ModelConfig& cfg = model->config();
    const Tokenizer& tok = model->tokenizer();
    Sampler greedy(SamplerConfig{0.0f, 0, 1.0f, 42});

    // ---------------------------------------------------------
    // 1. 64 MB KV Pool Capacity: FP32 KV vs F16C FP16 KV + Quality
    // ---------------------------------------------------------
    std::cout << "\n[Bench 1] 64 MB KV Cache Capacity & Quality (FP32 vs FP16)...\n";
    constexpr std::size_t kBudget64MB = 64ull * 1024ull * 1024ull;
    const int32_t seq_tokens_cap = 160;
    const std::size_t fp32_blk_bytes = static_cast<std::size_t>(cfg.n_layers) * 2 * cfg.kv_block_size * cfg.kv_dim() * 4;
    const std::size_t fp16_blk_bytes = fp32_blk_bytes / 2;
    const int32_t fp32_blocks = static_cast<int32_t>(kBudget64MB / fp32_blk_bytes);
    const int32_t fp16_blocks = static_cast<int32_t>(kBudget64MB / fp16_blk_bytes);
    const int32_t contiguous_cap = 1; // 2048 tokens * 24 KB/tok = 48 MB -> max 1 seq in 64 MB FP32
    const int32_t conc_fp32 = count_max_concurrent_seqs(cfg, KVDType::FP32, kBudget64MB, seq_tokens_cap);
    const int32_t conc_fp16 = count_max_concurrent_seqs(cfg, KVDType::FP16, kBudget64MB, seq_tokens_cap);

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
    const std::vector<int32_t> ppl_tokens = tok.encode(ppl_text);
    const double ppl_fp32_kv = eval_ppl_with_kv(*model, ppl_tokens, KVDType::FP32);
    const double ppl_fp16_kv = eval_ppl_with_kv(*model, ppl_tokens, KVDType::FP16);
    const double ppl_rel_diff = std::fabs(ppl_fp16_kv - ppl_fp32_kv) / ppl_fp32_kv;

    const std::vector<int32_t> q_prompt = tok.encode(
        "<|im_start|>system\nYou are a concise helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nExplain how PagedAttention reduces KV cache memory waste.<|im_end|>\n"
        "<|im_start|>assistant\n");
    const auto g_fp32 = run_greedy_with_kv(*model, q_prompt, 32, KVDType::FP32);
    const auto g_fp16 = run_greedy_with_kv(*model, q_prompt, 32, KVDType::FP16);
    int32_t greedy_match = 0;
    for (std::size_t i = 0; i < g_fp32.size() && i < g_fp16.size(); ++i) {
        if (g_fp32[i] == g_fp16[i]) greedy_match++;
    }
    std::cout << "  FP32 KV: " << fp32_blocks << " blocks -> " << conc_fp32 << " concurrent seqs ("
              << (static_cast<double>(conc_fp32) / contiguous_cap) << "x vs contiguous)\n"
              << "  FP16 KV: " << fp16_blocks << " blocks -> " << conc_fp16 << " concurrent seqs ("
              << (static_cast<double>(conc_fp16) / contiguous_cap) << "x vs contiguous, "
              << (static_cast<double>(conc_fp16) / std::max(1, conc_fp32)) << "x vs FP32 KV)\n"
              << std::setprecision(4)
              << "  PPL(" << ppl_tokens.size() << " tok): FP32_KV=" << ppl_fp32_kv
              << " FP16_KV=" << ppl_fp16_kv << " rel_diff=" << (ppl_rel_diff * 100.0) << "%\n"
              << "  Greedy parity (FP16 KV vs FP32 KV): " << greedy_match << "/32\n";

    // ---------------------------------------------------------
    // 2. Automatic Block-Hash Prefix Caching (APC + LRU): 4 distinct system prompts x 4 queries
    // ---------------------------------------------------------
    std::cout << "\n[Bench 2] Auto Block-Hash APC + LRU (4 distinct system prompts x 4 queries)...\n";
    const std::vector<std::string> sys_prompts = {
        "You are a C++20 compiler and SIMD engineer specializing in AVX2, FMA, F16C, OpenMP cache tiling, and zero-allocation runtime pools. Always provide exact, concise engineering answers without filler text. Focus on memory alignment, vector register pressure, cache line false sharing, and hardware roofline analysis when explaining optimizations.",
        "You are a database storage internals expert specializing in B+ trees, LSM-trees, write-ahead logging, buffer pool LRU replacement policies, MVCC snapshot isolation, and page-level CRC32 integrity verification. Answer every question clearly, concisely, and accurately with concrete systems terminology and invariants.",
        "You are a Linux kernel virtual memory specialist focusing on multi-level page tables, TLB shootdowns, copy-on-write fork semantics, huge pages, mmap zero-copy file I/O, and NUMA-aware memory allocation. Respond precisely and concisely using standard operating systems terminology and clear complexity bounds.",
        "You are a distributed systems architect specializing in consensus protocols, Raft leader election, quorum replication, backpressure scheduling, tail latency P99 optimization, and iteration-level continuous batching. Give concise, deterministic, technically rigorous responses grounded in production engineering."
    };
    const std::vector<std::string> user_queries = {
        "Summarize the core tradeoff in one sentence.",
        "Name two key performance bottlenecks.",
        "State one correctness invariant to test.",
        "Give a 1-line recommendation for production."
    };

    std::vector<InferenceRequest> apc_reqs;
    int32_t rid = 1;
    // Interleave across the 4 system prompts to exercise multi-prefix caching & LRU
    for (std::size_t q = 0; q < user_queries.size(); ++q) {
        for (std::size_t s = 0; s < sys_prompts.size(); ++s) {
            InferenceRequest r;
            r.req_id = rid++;
            r.prompt_tokens = tok.encode(
                "<|im_start|>system\n" + sys_prompts[s] + "<|im_end|>\n"
                "<|im_start|>user\n" + user_queries[q] + "<|im_end|>\n<|im_start|>assistant\n");
            r.max_new_tokens = 12;
            r.eos_token_id = 151645;
            apc_reqs.push_back(std::move(r));
        }
    }

    auto copy_reqs = [](const std::vector<InferenceRequest>& src) {
        std::vector<InferenceRequest> dst;
        dst.reserve(src.size());
        for (const auto& r : src) {
            InferenceRequest c;
            c.req_id = r.req_id;
            c.prompt_tokens = r.prompt_tokens;
            c.max_new_tokens = r.max_new_tokens;
            c.eos_token_id = r.eos_token_id;
            dst.push_back(std::move(c));
        }
        return dst;
    };

    ModelConfig kv_apc_cfg = cfg;
    kv_apc_cfg.kv_dtype = KVDType::FP16;
    PagedKVCacheManager kv_no_apc(kv_apc_cfg, 256);
    kv_no_apc.set_prefix_caching(false);
    ContinuousBatchScheduler sched_no_apc(4, 0);
    const BatchRunMetrics m_no_apc = sched_no_apc.run_all(copy_reqs(apc_reqs), *model, kv_no_apc, greedy);

    PagedKVCacheManager kv_apc(kv_apc_cfg, 256);
    kv_apc.set_prefix_caching(true);
    ContinuousBatchScheduler sched_apc(4, 0);
    const BatchRunMetrics m_apc = sched_apc.run_all(copy_reqs(apc_reqs), *model, kv_apc, greedy);

    std::unordered_map<int32_t, std::vector<int32_t>> ref_map;
    for (const auto& r : sched_no_apc.finished_requests()) ref_map[r.req_id] = r.generated_tokens;
    int32_t apc_parity = 0;
    for (const auto& r : sched_apc.finished_requests()) {
        if (ref_map[r.req_id] == r.generated_tokens) apc_parity++;
    }
    const uint64_t hits = kv_apc.apc_hits();
    const uint64_t misses = kv_apc.apc_misses();
    const double hit_rate = (hits + misses > 0)
        ? (static_cast<double>(hits) / static_cast<double>(hits + misses))
        : 0.0;
    const double apc_ttft_speedup = (m_apc.avg_ttft_ms > 0.0) ? (m_no_apc.avg_ttft_ms / m_apc.avg_ttft_ms) : 0.0;
    const KVTelemetry apc_tel = kv_apc.telemetry();
    const bool apc_conserved = (apc_tel.used_blocks + apc_tel.free_blocks + apc_tel.evictable_blocks == apc_tel.total_blocks) &&
                               (m_apc.peak_physical_utilization <= 1.0 + 1e-9);
    std::cout << std::setprecision(2)
              << "  APC parity=" << apc_parity << "/" << apc_reqs.size()
              << " | hits=" << hits << " misses=" << misses
              << " hit_rate=" << (hit_rate * 100.0) << "%\n"
              << "  avg_ttft_ms: baseline=" << m_no_apc.avg_ttft_ms
              << " vs apc=" << m_apc.avg_ttft_ms
              << " (speedup=" << apc_ttft_speedup << "x)"
              << " | peak_evictable=" << m_apc.peak_evictable_blocks
              << " conserved=" << (apc_conserved ? "true" : "false") << "\n";

    // ---------------------------------------------------------
    // 3. Scheduling-level Chunked Prefill ITL (1 long >=1024-tok prompt + 4 active decode seqs)
    // ---------------------------------------------------------
    std::cout << "\n[Bench 3] Chunked Prefill ITL (4 active Decode + 1 long >=1024-tok Prompt)...\n";
    std::string long_body;
    while (static_cast<int32_t>(tok.encode(long_body).size()) < 1024) {
        long_body +=
            "PagedAttention separates logical sequence positions from physical memory blocks so long prompts "
            "and concurrent decode requests share a compact pool with zero external fragmentation. ";
    }
    std::vector<int32_t> long_prompt = tok.encode(
        "<|im_start|>user\n" + long_body + "\nSummarize in one sentence.<|im_end|>\n<|im_start|>assistant\n");

    struct ITLRun {
        double p50_ms = 0.0;
        double p99_ms = 0.0;
        double max_ms = 0.0;
        int32_t total_steps = 0;
        std::unordered_map<int32_t, std::vector<int32_t>> outputs;
    };

    auto run_itl_experiment = [&](int32_t chunk_budget) -> ITLRun {
        ITLRun res;
        ModelConfig kc = cfg;
        kc.kv_dtype = KVDType::FP16;
        PagedKVCacheManager kv(kc, 256);
        ContinuousBatchScheduler sched(5, chunk_budget);

        for (int b = 0; b < 4; ++b) {
            InferenceRequest r;
            r.req_id = b + 1;
            r.prompt_tokens = tok.encode("List 3 facts about topic " + std::to_string(b + 1) + ".");
            r.max_new_tokens = 32;
            r.eos_token_id = -1;
            sched.submit(std::move(r));
        }
        // Admit the 4 decode requests into running_
        sched.step(*model, kv, greedy);
        sched.step(*model, kv, greedy);

        // Inject the >=1024-token prompt mid-flight
        InferenceRequest lp;
        lp.req_id = 5;
        lp.prompt_tokens = long_prompt;
        lp.max_new_tokens = 12;
        lp.eos_token_id = -1;
        sched.submit(std::move(lp));

        std::vector<double> step_ms;
        while (sched.has_pending()) {
            const bool had_decode = (sched.running_count() > 0);
            const auto t0 = std::chrono::steady_clock::now();
            sched.step(*model, kv, greedy);
            const auto t1 = std::chrono::steady_clock::now();
            if (had_decode) {
                step_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            res.total_steps++;
        }
        res.p50_ms = percentile(step_ms, 50.0);
        res.p99_ms = percentile(step_ms, 99.0);
        res.max_ms = percentile(step_ms, 100.0);
        for (const auto& r : sched.finished_requests()) {
            res.outputs[r.req_id] = r.generated_tokens;
        }
        return res;
    };

    const ITLRun itl_full = run_itl_experiment(0);
    const ITLRun itl_chunk128 = run_itl_experiment(128);
    int32_t itl_parity = 0;
    for (int id = 1; id <= 5; ++id) {
        if (itl_full.outputs.at(id) == itl_chunk128.outputs.at(id)) itl_parity++;
    }
    const double p99_reduction = (itl_chunk128.p99_ms > 0.0) ? (itl_full.p99_ms / itl_chunk128.p99_ms) : 0.0;
    std::cout << std::setprecision(2)
              << "  long_prompt_tokens=" << long_prompt.size() << " | parity=" << itl_parity << "/5\n"
              << "  Full prefill (budget=0):   P50=" << itl_full.p50_ms
              << " ms | P99=" << itl_full.p99_ms << " ms | max=" << itl_full.max_ms << " ms\n"
              << "  Chunked prefill (128 tok): P50=" << itl_chunk128.p50_ms
              << " ms | P99=" << itl_chunk128.p99_ms << " ms | max=" << itl_chunk128.max_ms
              << " ms | P99_reduction=" << p99_reduction << "x\n";

    // Write JSON report
    std::filesystem::create_directories(std::filesystem::path(args.out_json).parent_path());
    std::ofstream jf(args.out_json);
    jf << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"model\": \"" << args.model_path << "\",\n"
       << "  \"threads\": " << args.threads << ",\n"
       << "  \"kv_fp16_capacity_and_quality\": {\n"
       << "    \"budget_bytes\": " << kBudget64MB << ",\n"
       << "    \"seq_tokens\": " << seq_tokens_cap << ",\n"
       << "    \"fp32_blocks\": " << fp32_blocks << ",\n"
       << "    \"fp16_blocks\": " << fp16_blocks << ",\n"
       << "    \"contiguous_concurrent\": " << contiguous_cap << ",\n"
       << "    \"fp32_concurrent\": " << conc_fp32 << ",\n"
       << "    \"fp16_concurrent\": " << conc_fp16 << ",\n"
       << "    \"fp16_vs_contiguous_x\": " << (static_cast<double>(conc_fp16) / contiguous_cap) << ",\n"
       << "    \"fp16_vs_fp32_kv_x\": " << (static_cast<double>(conc_fp16) / std::max(1, conc_fp32)) << ",\n"
       << "    \"ppl_tokens\": " << ppl_tokens.size() << ",\n"
       << "    \"ppl_fp32_kv\": " << ppl_fp32_kv << ",\n"
       << "    \"ppl_fp16_kv\": " << ppl_fp16_kv << ",\n"
       << "    \"ppl_rel_diff_pct\": " << (ppl_rel_diff * 100.0) << ",\n"
       << "    \"greedy_32_match\": " << greedy_match << "\n"
       << "  },\n"
       << "  \"auto_prefix_cache_lru\": {\n"
       << "    \"total_requests\": " << apc_reqs.size() << ",\n"
       << "    \"parity_matches\": " << apc_parity << ",\n"
       << "    \"apc_hits\": " << hits << ",\n"
       << "    \"apc_misses\": " << misses << ",\n"
       << "    \"block_hit_rate_pct\": " << (hit_rate * 100.0) << ",\n"
       << "    \"baseline_avg_ttft_ms\": " << m_no_apc.avg_ttft_ms << ",\n"
       << "    \"apc_avg_ttft_ms\": " << m_apc.avg_ttft_ms << ",\n"
       << "    \"ttft_speedup_x\": " << apc_ttft_speedup << ",\n"
       << "    \"peak_evictable_blocks\": " << m_apc.peak_evictable_blocks << ",\n"
       << "    \"peak_physical_utilization\": " << m_apc.peak_physical_utilization << ",\n"
       << "    \"conserved\": " << (apc_conserved ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"chunked_prefill_itl\": {\n"
       << "    \"long_prompt_tokens\": " << long_prompt.size() << ",\n"
       << "    \"parity_matches\": " << itl_parity << ",\n"
       << "    \"full_p50_ms\": " << itl_full.p50_ms << ",\n"
       << "    \"full_p99_ms\": " << itl_full.p99_ms << ",\n"
       << "    \"full_max_ms\": " << itl_full.max_ms << ",\n"
       << "    \"chunk128_p50_ms\": " << itl_chunk128.p50_ms << ",\n"
       << "    \"chunk128_p99_ms\": " << itl_chunk128.p99_ms << ",\n"
       << "    \"chunk128_max_ms\": " << itl_chunk128.max_ms << ",\n"
       << "    \"p99_itl_reduction_x\": " << p99_reduction << "\n"
       << "  },\n"
       << "  \"crc32_table_inspect\": {\n"
       << "    \"tensors\": " << rep.tensors.size() << ",\n"
       << "    \"exact_matches\": " << crc_exact_matches << ",\n"
       << "    \"bitwise_ms\": " << crc_bitwise_ms << ",\n"
       << "    \"table_ms\": " << crc_table_ms << ",\n"
       << "    \"speedup_x\": " << crc_speedup << "\n"
       << "  }\n"
       << "}\n";

    std::cout << "\n[phase10] Report written to " << args.out_json << "\n";
    return (rep.all_valid && crc_exact_matches == rep.tensors.size() &&
            conc_fp16 >= 32 && apc_parity == static_cast<int32_t>(apc_reqs.size()) &&
            apc_conserved && itl_parity == 5) ? 0 : 1;
}
