#include "mini_infer/kernels.h"
#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"
#include "mini_infer/scheduler.h"
#include "mini_infer/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::atomic<bool>        g_track_allocs{false};
std::atomic<std::size_t> g_heap_alloc_count{0};

} // namespace

#if defined(__GNUC__) || defined(__clang__)
#define MINI_NOINLINE __attribute__((noinline))
#else
#define MINI_NOINLINE
#endif

MINI_NOINLINE void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_heap_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}

MINI_NOINLINE void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

MINI_NOINLINE void operator delete(void* p) noexcept {
    std::free(p);
}

MINI_NOINLINE void operator delete(void* p, std::size_t) noexcept {
    ::operator delete(p);
}

MINI_NOINLINE void operator delete[](void* p) noexcept {
    ::operator delete(p);
}

MINI_NOINLINE void operator delete[](void* p, std::size_t) noexcept {
    ::operator delete(p);
}

MINI_NOINLINE void* operator new(std::size_t sz, std::align_val_t al) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_heap_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    const std::size_t a = std::max<std::size_t>(static_cast<std::size_t>(al), sizeof(void*));
#ifdef _WIN32
    void* p = _aligned_malloc(sz ? sz : 1, a);
#else
    const std::size_t n = ((sz ? sz : 1) + a - 1) & ~(a - 1);
    void* p = std::aligned_alloc(a, n);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

MINI_NOINLINE void* operator new[](std::size_t sz, std::align_val_t al) {
    return ::operator new(sz, al);
}

MINI_NOINLINE void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

MINI_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t al) noexcept {
    ::operator delete(p, al);
}

MINI_NOINLINE void operator delete[](void* p, std::align_val_t al) noexcept {
    ::operator delete(p, al);
}

MINI_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t al) noexcept {
    ::operator delete(p, al);
}

using namespace mini_infer;

namespace {

int g_tests_run = 0;
int g_tests_failed = 0;

#define CHECK_TRUE(cond, msg)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "  [FAIL] " << __func__ << ":" << __LINE__ << " -> " << (msg)     \
                      << "\n";                                                             \
            g_tests_failed++;                                                              \
            return;                                                                        \
        }                                                                                  \
    } while (0)

double max_abs_diff(const float* a, const float* b, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

double cosine_similarity(const float* a, const float* b, std::size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 0.0) ? (dot / denom) : 1.0;
}

std::vector<float> random_vec(std::size_t n, uint32_t seed, float std_dev = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, std_dev);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

std::string resolve_fixture_path(const std::string& rel) {
    std::vector<std::string> candidates = {
        rel,
        "../" + rel,
        "../../" + rel,
    };
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c)) {
            return c;
        }
    }
    return rel;
}

void test_operators_aligned_and_irregular() {
    g_tests_run++;
    for (int32_t dim : {128, 131, 256, 333}) {
        auto x = random_vec(dim, 100 + dim);
        auto w = random_vec(dim, 200 + dim);
        std::vector<float> out_ref(dim), out_avx(dim);

        rmsnorm_naive(out_ref.data(), x.data(), w.data(), dim, 1e-5f);
        rmsnorm_avx2(out_avx.data(), x.data(), w.data(), dim, 1e-5f);
        double err = max_abs_diff(out_ref.data(), out_avx.data(), dim);
        CHECK_TRUE(err < 1e-5, "rmsnorm_avx2 mismatch: err=" + std::to_string(err));

        // Softmax normal + extreme values stability check
        std::vector<float> sm_ref = x;
        std::vector<float> sm_avx = x;
        sm_ref[0] = 1e4f;
        sm_avx[0] = 1e4f;
        sm_ref[dim - 1] = -1e4f;
        sm_avx[dim - 1] = -1e4f;
        softmax_naive(sm_ref.data(), dim);
        softmax_avx2(sm_avx.data(), dim);
        double sm_sum = 0.0;
        for (float v : sm_avx) {
            CHECK_TRUE(std::isfinite(v), "softmax produced non-finite value");
            sm_sum += v;
        }
        CHECK_TRUE(std::fabs(sm_sum - 1.0) < 1e-5, "softmax sum != 1");
        CHECK_TRUE(max_abs_diff(sm_ref.data(), sm_avx.data(), dim) < 1e-5, "softmax_avx2 mismatch");

        // SwiGLU
        auto g = random_vec(dim, 300 + dim);
        auto u = random_vec(dim, 400 + dim);
        swiglu_naive(out_ref.data(), g.data(), u.data(), dim);
        swiglu_avx2(out_avx.data(), g.data(), u.data(), dim);
        CHECK_TRUE(max_abs_diff(out_ref.data(), out_avx.data(), dim) < 1e-5, "swiglu_avx2 mismatch");
    }

    // RoPE GQA check
    {
        const int32_t n_heads = 6, n_kv_heads = 2, head_dim = 64, pos = 17;
        auto q_ref = random_vec(n_heads * head_dim, 501);
        auto k_ref = random_vec(n_kv_heads * head_dim, 502);
        auto q_avx = q_ref;
        auto k_avx = k_ref;
        rope_naive(q_ref.data(), k_ref.data(), n_heads, n_kv_heads, head_dim, pos, 10000.0f);
        rope_avx2(q_avx.data(), k_avx.data(), n_heads, n_kv_heads, head_dim, pos, 10000.0f);
        CHECK_TRUE(max_abs_diff(q_ref.data(), q_avx.data(), q_ref.size()) < 1e-6, "rope q mismatch");
        CHECK_TRUE(max_abs_diff(k_ref.data(), k_avx.data(), k_ref.size()) < 1e-6, "rope k mismatch");
    }

    // GEMV + GEMM aligned and irregular dimensions
    for (auto shape : std::vector<std::pair<int32_t, int32_t>>{{256, 256}, {77, 131}, {512, 300}}) {
        const int32_t out_dim = shape.first;
        const int32_t in_dim  = shape.second;
        auto W = random_vec(static_cast<std::size_t>(out_dim) * in_dim, 601 + out_dim, 0.2f);
        auto x = random_vec(in_dim, 602 + in_dim, 0.5f);
        std::vector<float> y_ref(out_dim), y_avx(out_dim);

        gemv_fp32_naive(y_ref.data(), W.data(), x.data(), out_dim, in_dim);
        gemv_fp32_avx2(y_avx.data(), W.data(), x.data(), out_dim, in_dim);
        double err = max_abs_diff(y_ref.data(), y_avx.data(), out_dim);
        CHECK_TRUE(err < 1e-4, "gemv_fp32_avx2 mismatch: err=" + std::to_string(err));

        const int32_t M = 7; // non-multiple of 4 to test tail branch too
        auto A = random_vec(static_cast<std::size_t>(M) * in_dim, 701, 0.4f);
        std::vector<float> C_ref(M * out_dim), C_avx(M * out_dim);
        gemm_fp32_naive(C_ref.data(), A.data(), W.data(), M, out_dim, in_dim);
        gemm_fp32_avx2(C_avx.data(), A.data(), W.data(), M, out_dim, in_dim);
        double gerr = max_abs_diff(C_ref.data(), C_avx.data(), C_ref.size());
        CHECK_TRUE(gerr < 1e-4, "gemm_fp32_avx2 mismatch: err=" + std::to_string(gerr));
    }

    std::cout << "  [PASS] test_operators_aligned_and_irregular\n";
}

void test_quantization_q8_0() {
    g_tests_run++;
    ArenaAllocator scratch(1024 * 1024);

    for (auto shape : std::vector<std::pair<int32_t, int32_t>>{{256, 512}, {77, 131}}) {
        const int32_t out_dim = shape.first;
        const int32_t in_dim  = shape.second;
        auto W = random_vec(static_cast<std::size_t>(out_dim) * in_dim, 800 + out_dim, 0.25f);
        auto x = random_vec(in_dim, 900 + in_dim, 0.5f);

        QuantStats stats{};
        QuantizedMatrixQ8 qm = quantize_fp32_to_q8_0(W.data(), out_dim, in_dim, &stats);
        CHECK_TRUE(stats.cosine_sim > 0.999, "Q8_0 weight cosine_sim too low");
        if (in_dim % kQ8GroupSize == 0) {
            CHECK_TRUE(stats.compression_ratio > 3.5, "Q8_0 aligned compression ratio < 3.5");
        } else {
            CHECK_TRUE(stats.compression_ratio > 2.8, "Q8_0 padded compression ratio < 2.8");
        }

        // Verify scalar vs AVX2 vector quantization agreement (allowing rounding tie differences <= 1 LSB)
        std::vector<int8_t> qs_ref(qm.padded_in_dim), qs_avx(qm.padded_in_dim);
        std::vector<float> sc_ref(qm.groups_per_row), sc_avx(qm.groups_per_row);
        quantize_vec_q8_0(x.data(), in_dim, qs_ref.data(), sc_ref.data());
        quantize_vec_q8_0_avx2(x.data(), in_dim, qs_avx.data(), sc_avx.data());
        CHECK_TRUE(max_abs_diff(sc_ref.data(), sc_avx.data(), qm.groups_per_row) < 1e-6, "q8 scale mismatch");
        for (int32_t i = 0; i < qm.padded_in_dim; ++i) {
            CHECK_TRUE(std::abs(static_cast<int>(qs_ref[i]) - static_cast<int>(qs_avx[i])) <= 1,
                       "q8 vec quant diff > 1 LSB");
        }

        std::vector<float> y_fp32(out_dim), y_q8_naive(out_dim), y_q8_avx(out_dim);
        gemv_fp32_naive(y_fp32.data(), W.data(), x.data(), out_dim, in_dim);
        scratch.reset();
        gemv_q8_0_naive(y_q8_naive.data(), qm, x.data(), &scratch);
        scratch.reset();
        gemv_q8_0_avx2(y_q8_avx.data(), qm, x.data(), &scratch);

        double sim_naive = cosine_similarity(y_fp32.data(), y_q8_naive.data(), out_dim);
        double sim_avx   = cosine_similarity(y_fp32.data(), y_q8_avx.data(), out_dim);
        CHECK_TRUE(sim_naive > 0.998, "gemv_q8_0_naive cosine_sim < 0.998");
        CHECK_TRUE(sim_avx > 0.998, "gemv_q8_0_avx2 cosine_sim < 0.998");
        CHECK_TRUE(sim_naive > 0.999, "gemv_q8_0_naive cosine_sim < 0.999");
        CHECK_TRUE(sim_avx > 0.999, "gemv_q8_0_avx2 cosine_sim < 0.999");

        // Compare GEMM Q8_0 vs FP32
        const int32_t M = 5;
        auto A = random_vec(static_cast<std::size_t>(M) * in_dim, 950, 0.5f);
        std::vector<float> C_fp32(M * out_dim), C_q8(M * out_dim);
        gemm_fp32_naive(C_fp32.data(), A.data(), W.data(), M, out_dim, in_dim);
        scratch.reset();
        gemm_q8_0_avx2(C_q8.data(), A.data(), qm, M, &scratch);
        double gemm_sim = cosine_similarity(C_fp32.data(), C_q8.data(), C_fp32.size());
        CHECK_TRUE(gemm_sim > 0.998, "gemm_q8_0_avx2 cosine_sim < 0.998");
        CHECK_TRUE(gemm_sim > 0.999, "gemm_q8_0_avx2 cosine_sim < 0.999");
    }

    std::cout << "  [PASS] test_quantization_q8_0\n";
}

void test_paged_kv_cache_and_cow() {
    g_tests_run++;
    ModelConfig cfg;
    cfg.dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.kv_block_size = 16;
    cfg.max_seq_len = 256;

    const int32_t num_blocks = 16;
    PagedKVCacheManager kv(cfg, num_blocks);
    CHECK_TRUE(kv.free_blocks() == num_blocks, "initial free blocks mismatch");

    // 1. Verify multi-block PagedAttention matches dense contiguous attention
    const int32_t seq_len = 50; // spans 4 physical blocks (16 + 16 + 16 + 2)
    const int32_t kv_dim = cfg.kv_dim();
    std::vector<float> dense_k(static_cast<std::size_t>(seq_len) * kv_dim);
    std::vector<float> dense_v(static_cast<std::size_t>(seq_len) * kv_dim);

    CHECK_TRUE(kv.allocate_sequence(1), "allocate seq 1 failed");
    auto k_all = random_vec(dense_k.size(), 1101);
    auto v_all = random_vec(dense_v.size(), 1102);

    for (int32_t t = 0; t < seq_len; ++t) {
        int32_t blk = -1, off = 0;
        CHECK_TRUE(kv.append_token_slot(1, blk, off), "append_token_slot failed");
        const float* kt = k_all.data() + static_cast<std::size_t>(t) * kv_dim;
        const float* vt = v_all.data() + static_cast<std::size_t>(t) * kv_dim;
        kv.write_kv(0, blk, off, kt, vt);
        std::copy(kt, kt + kv_dim, dense_k.data() + static_cast<std::size_t>(t) * kv_dim);
        std::copy(vt, vt + kv_dim, dense_v.data() + static_cast<std::size_t>(t) * kv_dim);
    }

    auto q = random_vec(cfg.dim, 1103);
    std::vector<float> out_dense(cfg.dim), out_paged_naive(cfg.dim), out_paged_avx(cfg.dim);
    dense_attention_reference(out_dense.data(), q.data(), dense_k.data(), dense_v.data(),
                              seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim());
    kv.paged_attention_decode(1, 0, q.data(), out_paged_naive.data(), false);
    kv.paged_attention_decode(1, 0, q.data(), out_paged_avx.data(), true);

    CHECK_TRUE(max_abs_diff(out_dense.data(), out_paged_naive.data(), cfg.dim) < 1e-5,
               "paged_attention naive != dense");
    CHECK_TRUE(max_abs_diff(out_dense.data(), out_paged_avx.data(), cfg.dim) < 1e-5,
               "paged_attention avx2 != dense");
    kv.free_sequence(1);
    CHECK_TRUE(kv.free_blocks() == num_blocks, "free_sequence leaked blocks");

    // 2. Verify Prefix Sharing & Copy-on-Write isolation
    CHECK_TRUE(kv.allocate_sequence(10), "allocate parent failed");
    const int32_t prefix_len = 20; // 1 full block (16) + 1 partial block (4)
    for (int32_t t = 0; t < prefix_len; ++t) {
        int32_t blk = -1, off = 0;
        CHECK_TRUE(kv.append_token_slot(10, blk, off), "append parent failed");
        std::vector<float> kt(kv_dim, static_cast<float>(t + 1));
        std::vector<float> vt(kv_dim, static_cast<float>(t + 101));
        kv.write_kv(0, blk, off, kt.data(), vt.data());
    }
    const int32_t free_before_fork = kv.free_blocks();
    CHECK_TRUE(kv.fork_sequence(10, 11), "fork_sequence failed");
    CHECK_TRUE(kv.free_blocks() == free_before_fork, "fork should not allocate new blocks immediately");

    const auto& tbl10 = kv.get_table(10);
    const auto& tbl11 = kv.get_table(11);
    CHECK_TRUE(tbl10.block_ids == tbl11.block_ids, "forked blocks should match parent");
    CHECK_TRUE(kv.block_ref_count(tbl10.block_ids[0]) == 2, "shared full block ref_count != 2");
    CHECK_TRUE(kv.block_ref_count(tbl10.block_ids[1]) == 2, "shared tail block ref_count != 2");

    // Child appends a token into the shared partial tail block -> triggers CoW!
    int32_t c_blk = -1, c_off = 0;
    CHECK_TRUE(kv.append_token_slot(11, c_blk, c_off), "child append failed");
    CHECK_TRUE(kv.cow_copy_count() == 1, "CoW did not trigger on shared partial block");
    CHECK_TRUE(c_off == 4, "child offset unexpected");
    CHECK_TRUE(kv.get_table(11).block_ids[0] == kv.get_table(10).block_ids[0],
               "full prefix block should stay shared");
    CHECK_TRUE(kv.get_table(11).block_ids[1] != kv.get_table(10).block_ids[1],
               "tail block should have diverged after CoW");
    CHECK_TRUE(kv.block_ref_count(kv.get_table(10).block_ids[0]) == 2, "prefix block ref_count != 2");
    CHECK_TRUE(kv.block_ref_count(kv.get_table(10).block_ids[1]) == 1, "parent tail ref_count != 1");
    CHECK_TRUE(kv.block_ref_count(kv.get_table(11).block_ids[1]) == 1, "child tail ref_count != 1");

    std::vector<float> child_k(kv_dim, 999.0f), child_v(kv_dim, 888.0f);
    kv.write_kv(0, c_blk, c_off, child_k.data(), child_v.data());

    // Parent appends its own token at offset 4 with completely different values -> no corruption
    int32_t p_blk = -1, p_off = 0;
    CHECK_TRUE(kv.append_token_slot(10, p_blk, p_off), "parent append failed");
    CHECK_TRUE(p_blk != c_blk && p_off == 4, "parent isolation failed");
    std::vector<float> parent_k(kv_dim, -77.0f), parent_v(kv_dim, -66.0f);
    kv.write_kv(0, p_blk, p_off, parent_k.data(), parent_v.data());

    // Verify child slot 4 wasn't overwritten by parent
    CHECK_TRUE(std::fabs(kv.k_slot_ptr(0, c_blk, 4)[0] - 999.0f) < 1e-6, "child data corrupted");
    CHECK_TRUE(std::fabs(kv.k_slot_ptr(0, p_blk, 4)[0] - (-77.0f)) < 1e-6, "parent data corrupted");

    kv.free_sequence(10);
    kv.free_sequence(11);
    CHECK_TRUE(kv.free_blocks() == num_blocks, "CoW cleanup leaked blocks");

    std::cout << "  [PASS] test_paged_kv_cache_and_cow\n";
}

void test_scheduler_and_preemption() {
    g_tests_run++;
    ModelConfig cfg;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 1;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 128;
    cfg.max_seq_len = 128;
    cfg.kv_block_size = 8;

    auto model = LlamaModel::create_synthetic(cfg, 123, BackendType::AVX2_FP32, false);
    Sampler sampler(SamplerConfig{0.0f, 40, 0.9f, 42});

    // Constrain KV blocks to 6 blocks (6 * 8 = 48 token slots total) while running 4 requests
    // whose combined lengths exceed 48 tokens -> forces preemption & recovery!
    const int32_t tight_blocks = 6;
    PagedKVCacheManager kv(cfg, tight_blocks);
    ContinuousBatchScheduler sched(4);

    std::vector<InferenceRequest> reqs;
    for (int32_t i = 0; i < 4; ++i) {
        InferenceRequest r;
        r.req_id = i + 1;
        r.prompt_tokens = {1, 2, 3, 4, 5, 6}; // 6 tokens (1 block)
        r.max_new_tokens = 18;                // total 24 tokens (3 blocks each => 4*3=12 > 6 blocks!)
        reqs.push_back(std::move(r));
    }

    BatchRunMetrics metrics = sched.run_all(std::move(reqs), *model, kv, sampler);
    CHECK_TRUE(metrics.completed_requests == 4, "not all requests completed under preemption");
    CHECK_TRUE(metrics.total_generated_tokens == 72, "unexpected total generated tokens");
    CHECK_TRUE(metrics.total_preemptions > 0, "expected KV preemption to occur under tight block budget");
    CHECK_TRUE(kv.free_blocks() == tight_blocks, "scheduler leaked KV blocks after completion");

    for (const auto& r : sched.finished_requests()) {
        CHECK_TRUE(static_cast<int32_t>(r.generated_tokens.size()) == 18, "request missing generated tokens");
    }

    std::cout << "  [PASS] test_scheduler_and_preemption (preemptions=" << metrics.total_preemptions << ")\n";
}

void test_end_to_end_python_golden() {
    g_tests_run++;
    const std::string model_path  = resolve_fixture_path("tests/data/tiny_model.minf");
    const std::string golden_path = resolve_fixture_path("tests/data/golden_logits.bin");

    std::ifstream gf(golden_path, std::ios::binary);
    CHECK_TRUE(gf.is_open(), "failed to open golden_logits.bin at " + golden_path);

    uint32_t num_prompt = 0, num_steps = 0;
    int32_t vocab_size = 0;
    gf.read(reinterpret_cast<char*>(&num_prompt), sizeof(uint32_t));
    gf.read(reinterpret_cast<char*>(&num_steps), sizeof(uint32_t));
    gf.read(reinterpret_cast<char*>(&vocab_size), sizeof(int32_t));

    std::vector<int32_t> prompt_tokens(num_prompt);
    std::vector<int32_t> golden_preds(num_steps);
    std::vector<float>   golden_logits(static_cast<std::size_t>(num_steps) * vocab_size);

    gf.read(reinterpret_cast<char*>(prompt_tokens.data()), num_prompt * sizeof(int32_t));
    gf.read(reinterpret_cast<char*>(golden_preds.data()), num_steps * sizeof(int32_t));
    gf.read(reinterpret_cast<char*>(golden_logits.data()), golden_logits.size() * sizeof(float));
    CHECK_TRUE(gf.good(), "truncated golden_logits.bin");

    auto model = LlamaModel::load_from_minf(model_path, BackendType::NAIVE_FP32, true);
    CHECK_TRUE(model->config().vocab_size == vocab_size, "vocab_size mismatch");
    Sampler greedy(SamplerConfig{0.0f, 40, 0.9f, 42});

    // Test NAIVE_FP32, AVX2_FP32 (both token-by-token and prefill), and AVX2_INT8
    for (BackendType bt : {BackendType::NAIVE_FP32, BackendType::AVX2_FP32, BackendType::AVX2_INT8}) {
        model->set_backend(bt);
        PagedKVCacheManager kv(model->config(), 16);
        kv.allocate_sequence(0);

        std::vector<float> logits(vocab_size);
        CHECK_TRUE(model->forward_prefill(0, prompt_tokens, 0, kv, logits.data()), "prefill failed");

        const float* ref0 = golden_logits.data();
        double err0 = max_abs_diff(logits.data(), ref0, vocab_size);
        double sim0 = cosine_similarity(logits.data(), ref0, vocab_size);
        int32_t pred0 = greedy.sample(logits.data(), vocab_size);

        if (bt != BackendType::AVX2_INT8) {
            CHECK_TRUE(err0 < 1e-4, std::string(backend_name(bt)) + " prefill err=" + std::to_string(err0));
            CHECK_TRUE(pred0 == golden_preds[0], std::string(backend_name(bt)) + " prefill top-1 mismatch");
        } else {
            CHECK_TRUE(sim0 > 0.99, "INT8 prefill cosine_sim=" + std::to_string(sim0));
            CHECK_TRUE(pred0 == golden_preds[0], "INT8 prefill top-1 mismatch");
        }

        int32_t cur_tok = pred0;
        for (uint32_t s = 1; s < num_steps; ++s) {
            const int32_t pos = static_cast<int32_t>(num_prompt + s - 1);
            CHECK_TRUE(model->forward_token(0, cur_tok, pos, kv, logits.data()), "decode failed");

            const float* refs = golden_logits.data() + static_cast<std::size_t>(s) * vocab_size;
            double errs = max_abs_diff(logits.data(), refs, vocab_size);
            double sims = cosine_similarity(logits.data(), refs, vocab_size);
            int32_t preds = greedy.sample(logits.data(), vocab_size);

            if (bt != BackendType::AVX2_INT8) {
                CHECK_TRUE(errs < 1e-4, std::string(backend_name(bt)) + " step err=" + std::to_string(errs));
                CHECK_TRUE(preds == golden_preds[s], std::string(backend_name(bt)) + " step top-1 mismatch");
            } else {
                CHECK_TRUE(sims > 0.99, "INT8 step cosine_sim=" + std::to_string(sims));
                CHECK_TRUE(preds == golden_preds[s], "INT8 step top-1 mismatch");
            }
            cur_tok = preds;
        }
        kv.free_sequence(0);
    }

    std::cout << "  [PASS] test_end_to_end_python_golden (FP32 max_err < 1e-4, INT8 cos_sim > 0.99 & 100% top-1 match)\n";
}

void test_minf_v2_and_qkv_bias() {
    g_tests_run++;

    // 1. Verify rope_apply_cached matches rope_naive
    {
        const int32_t n_heads = 6, n_kv_heads = 2, head_dim = 64, pos = 19;
        const float theta = 1000000.0f;
        const int32_t half = head_dim / 2;
        std::vector<float> cos_row(half), sin_row(half);
        for (int32_t i = 0; i < half; ++i) {
            const double freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / head_dim);
            const double angle = static_cast<double>(pos) * freq;
            cos_row[i] = static_cast<float>(std::cos(angle));
            sin_row[i] = static_cast<float>(std::sin(angle));
        }
        auto q_ref = random_vec(n_heads * head_dim, 1701);
        auto k_ref = random_vec(n_kv_heads * head_dim, 1702);
        auto q_chk = q_ref;
        auto k_chk = k_ref;
        rope_naive(q_ref.data(), k_ref.data(), n_heads, n_kv_heads, head_dim, pos, theta);
        rope_apply_cached(q_chk.data(), k_chk.data(), n_heads, n_kv_heads, head_dim, cos_row.data(), sin_row.data());
        CHECK_TRUE(max_abs_diff(q_ref.data(), q_chk.data(), q_ref.size()) < 1e-5, "rope_apply_cached q mismatch");
        CHECK_TRUE(max_abs_diff(k_ref.data(), k_chk.data(), k_ref.size()) < 1e-5, "rope_apply_cached k mismatch");
    }

    // 2. Build a tiny .minf v2 file with QKV bias + tied embeddings + CRC32 tensor directory
    const std::filesystem::path tmp_path = std::filesystem::temp_directory_path() / "mini_infer_test_v2.minf";
    const int32_t dim = 64, hidden = 128, n_layers = 1, n_heads = 4, n_kv_heads = 2, vocab = 64, max_seq = 64;
    const int32_t kv_dim = n_kv_heads * (dim / n_heads);

    struct Spec { std::string name; std::vector<int64_t> shape; std::vector<float> data; };
    std::vector<Spec> specs;
    auto add_spec = [&](const std::string& name, std::vector<int64_t> shape, uint32_t seed, bool ones = false) {
        std::size_t n = 1;
        for (auto d : shape) n *= static_cast<std::size_t>(d);
        std::vector<float> v = ones ? std::vector<float>(n, 1.0f) : random_vec(n, seed, 0.08f);
        specs.push_back({name, std::move(shape), std::move(v)});
    };

    add_spec("model.embed_tokens.weight", {vocab, dim}, 2001);
    add_spec("model.layers.0.input_layernorm.weight", {dim}, 2002, true);
    add_spec("model.layers.0.self_attn.q_proj.weight", {dim, dim}, 2003);
    add_spec("model.layers.0.self_attn.k_proj.weight", {kv_dim, dim}, 2004);
    add_spec("model.layers.0.self_attn.v_proj.weight", {kv_dim, dim}, 2005);
    add_spec("model.layers.0.self_attn.q_proj.bias", {dim}, 2006);
    add_spec("model.layers.0.self_attn.k_proj.bias", {kv_dim}, 2007);
    add_spec("model.layers.0.self_attn.v_proj.bias", {kv_dim}, 2008);
    add_spec("model.layers.0.self_attn.o_proj.weight", {dim, dim}, 2009);
    add_spec("model.layers.0.post_attention_layernorm.weight", {dim}, 2010, true);
    add_spec("model.layers.0.mlp.gate_proj.weight", {hidden, dim}, 2011);
    add_spec("model.layers.0.mlp.up_proj.weight", {hidden, dim}, 2012);
    add_spec("model.layers.0.mlp.down_proj.weight", {dim, hidden}, 2013);
    add_spec("model.norm.weight", {dim}, 2014, true);

    auto align64 = [](uint64_t x) -> uint64_t { return (x + 63ull) & ~63ull; };
    uint64_t cur_off = align64(sizeof(MinfHeader) + specs.size() * sizeof(MinfTensorEntry));

    std::vector<MinfTensorEntry> entries(specs.size());
    for (std::size_t i = 0; i < specs.size(); ++i) {
        MinfTensorEntry e{};
        std::strncpy(e.name, specs[i].name.c_str(), sizeof(e.name) - 1);
        e.dtype = static_cast<uint32_t>(MinfDType::FP32);
        e.ndim = static_cast<uint32_t>(specs[i].shape.size());
        for (std::size_t d = 0; d < specs[i].shape.size(); ++d) e.shape[d] = specs[i].shape[d];
        e.offset = cur_off;
        e.nbytes = specs[i].data.size() * sizeof(float);
        e.crc32 = compute_crc32(reinterpret_cast<const uint8_t*>(specs[i].data.data()), static_cast<std::size_t>(e.nbytes));
        entries[i] = e;
        cur_off = align64(cur_off + e.nbytes);
    }

    MinfHeader hdr{};
    hdr.magic = kMinfMagic;
    hdr.version = kMinfVersionV2;
    hdr.dim = dim;
    hdr.hidden_dim = hidden;
    hdr.n_layers = n_layers;
    hdr.n_heads = n_heads;
    hdr.n_kv_heads = n_kv_heads;
    hdr.vocab_size = vocab;
    hdr.max_seq_len = max_seq;
    hdr.rms_norm_eps = 1e-6f;
    hdr.rope_theta = 1000000.0f;
    hdr.tie_word_embeddings = 1;
    hdr.flags = kMinfFlagHasQKVBias;
    hdr.tensor_count = static_cast<uint32_t>(specs.size());

    {
        std::ofstream out(tmp_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(entries.data()), entries.size() * sizeof(MinfTensorEntry));
        for (std::size_t i = 0; i < specs.size(); ++i) {
            const uint64_t pos = static_cast<uint64_t>(out.tellp());
            if (entries[i].offset > pos) {
                std::vector<char> zeros(static_cast<std::size_t>(entries[i].offset - pos), 0);
                out.write(zeros.data(), zeros.size());
            }
            out.write(reinterpret_cast<const char*>(specs[i].data.data()), static_cast<std::streamsize>(entries[i].nbytes));
        }
    }

    MinfInspectReport rep = LlamaModel::inspect_minf_v2(tmp_path.string());
    CHECK_TRUE(rep.all_valid, "inspect_minf_v2 failed on valid v2 fixture");
    CHECK_TRUE(rep.tensors.size() == specs.size(), "inspect tensor count mismatch");

    {
        auto model = LlamaModel::load_from_minf(tmp_path.string(), BackendType::AVX2_FP32, false);
        PagedKVCacheManager kv1(model->config(), 8), kv2(model->config(), 8);
        kv1.allocate_sequence(0);
        kv2.allocate_sequence(0);

        std::vector<int32_t> prompt = {3, 7, 11, 15};
        std::vector<float> logits_prefill(vocab), logits_seq(vocab);
        CHECK_TRUE(model->forward_prefill(0, prompt, 0, kv1, logits_prefill.data()), "v2 prefill failed");
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            CHECK_TRUE(model->forward_token(0, prompt[i], static_cast<int32_t>(i), kv2, logits_seq.data()), "v2 token failed");
        }
        double diff = max_abs_diff(logits_prefill.data(), logits_seq.data(), vocab);
        CHECK_TRUE(diff < 1e-4, "v2 prefill vs token-by-token mismatch: " + std::to_string(diff));
    }

    std::filesystem::remove(tmp_path);
    std::cout << "  [PASS] test_minf_v2_and_qkv_bias\n";
}

void test_chunked_prefill_and_arena_scope() {
    g_tests_run++;

    ModelConfig cfg;
    cfg.dim = 64;
    cfg.hidden_dim = 192;
    cfg.n_layers = 4;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 128;
    cfg.max_seq_len = 1024;
    cfg.kv_block_size = 16;

    auto model = LlamaModel::create_synthetic(cfg, 404, BackendType::AVX2_FP32, true);
    const int32_t M = 600; // > LlamaModel::kPrefillChunkSize (256) and > old 512 hard limit
    std::vector<int32_t> prompt(M);
    for (int32_t i = 0; i < M; ++i) {
        prompt[i] = (i * 7 + 3) % cfg.vocab_size;
    }

    for (BackendType bt : {BackendType::AVX2_FP32, BackendType::AVX2_INT8}) {
        model->set_backend(bt);
        PagedKVCacheManager kv_chunked(cfg, 48), kv_seq(cfg, 48);
        kv_chunked.allocate_sequence(0);
        kv_seq.allocate_sequence(0);

        std::vector<float> logits_chunked(cfg.vocab_size), logits_seq(cfg.vocab_size);
        CHECK_TRUE(model->forward_prefill(0, prompt, 0, kv_chunked, logits_chunked.data()),
                   std::string("chunked prefill failed for ") + backend_name(bt));
        CHECK_TRUE(model->arena_peak_bytes() <= model->arena_capacity_bytes(),
                   "arena peak exceeded capacity");

        for (int32_t i = 0; i < M; ++i) {
            CHECK_TRUE(model->forward_token(0, prompt[i], i, kv_seq, logits_seq.data()),
                       "token-by-token reference failed");
        }

        const double err = max_abs_diff(logits_chunked.data(), logits_seq.data(), cfg.vocab_size);
        const double sim = cosine_similarity(logits_chunked.data(), logits_seq.data(), cfg.vocab_size);
        // Note: INT8 gemm_q8_0_avx2 and gemv_q8_0_avx2 compute the exact same Q8_0 integer dot math
        CHECK_TRUE(err < 1e-4, std::string(backend_name(bt)) + " M=600 chunked vs seq err=" + std::to_string(err));
        CHECK_TRUE(sim > 0.99999, std::string(backend_name(bt)) + " M=600 chunked vs seq sim=" + std::to_string(sim));
        kv_chunked.free_sequence(0);
        kv_seq.free_sequence(0);
    }

    std::cout << "  [PASS] test_chunked_prefill_and_arena_scope (M=600 FP32 & INT8)\n";
}

void test_streaming_utf8_decoder() {
    g_tests_run++;

    Tokenizer tok(6);
    tok.load_vocab({
        "A",
        "\xE4\xBD",         // first 2 bytes of '你' (U+4F60)
        "\xA0",             // last byte of '你'
        "\xF0\x9F",         // first 2 bytes of '👋' (U+1F44B)
        "\x91\x8B",         // last 2 bytes of '👋'
        "!"
    });

    StreamingDecoder dec(tok);
    CHECK_TRUE(dec.push(0) == "A", "ASCII push failed");
    CHECK_TRUE(dec.push(1).empty(), "incomplete 3-byte UTF-8 emitted early");
    CHECK_TRUE(dec.push(2) == "\xE4\xBD\xA0", "completed 3-byte CJK char mismatch");
    CHECK_TRUE(dec.push(3).empty(), "incomplete 4-byte UTF-8 emitted early");
    CHECK_TRUE(dec.push(4) == "\xF0\x9F\x91\x8B", "completed 4-byte Emoji mismatch");
    CHECK_TRUE(dec.push(5) == "!", "trailing ASCII push failed");
    CHECK_TRUE(dec.flush().empty(), "flush should be empty on clean stream");

    // Trailing truncated UTF-8 sequence should flush safely without dropping bytes silently
    CHECK_TRUE(dec.push(1).empty(), "incomplete prefix should buffer");
    CHECK_TRUE(!dec.flush().empty(), "truncated tail should flush replacement");

    std::cout << "  [PASS] test_streaming_utf8_decoder\n";
}

void test_zero_heap_alloc_decode() {
    g_tests_run++;

    ModelConfig cfg;
    cfg.dim = 64;
    cfg.hidden_dim = 192;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 256;
    cfg.max_seq_len = 256;
    cfg.kv_block_size = 16;

    auto model = LlamaModel::create_synthetic(cfg, 515, BackendType::AVX2_FP32, true);
    std::vector<float> logits(cfg.vocab_size);
    std::vector<int32_t> prompt = {1, 2, 3, 4};

    const SamplerConfig greedy_cfg{0.0f, 40, 0.9f, 42};
    const SamplerConfig topk_cfg{0.8f, 40, 0.9f, 42};

    for (BackendType bt : {BackendType::AVX2_FP32, BackendType::AVX2_INT8}) {
        model->set_backend(bt);
        for (const SamplerConfig& sc : {greedy_cfg, topk_cfg}) {
            PagedKVCacheManager kv(cfg, 16);
            kv.allocate_sequence(0);
            Sampler sampler(sc, cfg.vocab_size);

            CHECK_TRUE(model->forward_prefill(0, prompt, 0, kv, logits.data()), "prefill failed");
            int32_t tok = sampler.sample(logits.data(), cfg.vocab_size);

            // Warmup 1 decode token so ThreadPool workers are initialized before tracking
            CHECK_TRUE(model->forward_token(0, tok, static_cast<int32_t>(prompt.size()), kv, logits.data()),
                       "warmup decode failed");
            tok = sampler.sample(logits.data(), cfg.vocab_size);

            g_heap_alloc_count.store(0, std::memory_order_release);
            g_track_allocs.store(true, std::memory_order_release);

            for (int32_t step = 0; step < 64; ++step) {
                const int32_t pos = static_cast<int32_t>(prompt.size()) + 1 + step;
                const bool ok = model->forward_token(0, tok, pos, kv, logits.data());
                if (!ok) {
                    g_track_allocs.store(false, std::memory_order_release);
                    CHECK_TRUE(false, "forward_token failed during zero-alloc loop");
                }
                tok = sampler.sample(logits.data(), cfg.vocab_size);
            }

            g_track_allocs.store(false, std::memory_order_release);
            const std::size_t allocs = g_heap_alloc_count.load(std::memory_order_acquire);
            CHECK_TRUE(allocs == 0,
                       std::string("non-zero heap allocations in decode (")
                       + backend_name(bt) + ", temp=" + std::to_string(sc.temperature)
                       + "): count=" + std::to_string(allocs));

            kv.free_sequence(0);
        }
    }

    std::cout << "  [PASS] test_zero_heap_alloc_decode (64 steps x 4 configs = 0 heap allocs)\n";
}

void test_offline_q8_minf_v2() {
    g_tests_run++;

    const std::filesystem::path tmp_path = std::filesystem::temp_directory_path() / "mini_infer_test_q8_v2.minf";
    const int32_t dim = 64, hidden = 128, n_layers = 1, n_heads = 4, n_kv_heads = 2, vocab = 64, max_seq = 64;
    const int32_t kv_dim = n_kv_heads * (dim / n_heads);
    auto align64 = [](uint64_t x) -> uint64_t { return (x + 63ull) & ~63ull; };

    struct EntryBuild {
        std::string name;
        MinfDType dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<EntryBuild> items;

    auto add_fp32 = [&](const std::string& name, std::vector<int64_t> shape, uint32_t seed, bool ones = false) {
        std::size_t n = 1;
        for (auto d : shape) n *= static_cast<std::size_t>(d);
        std::vector<float> v = ones ? std::vector<float>(n, 1.0f) : random_vec(n, seed, 0.08f);
        std::vector<uint8_t> raw(n * sizeof(float));
        std::memcpy(raw.data(), v.data(), raw.size());
        items.push_back({name, MinfDType::FP32, std::move(shape), std::move(raw)});
    };

    auto add_q8 = [&](const std::string& name, int32_t out_dim, int32_t in_dim, uint32_t seed) {
        std::vector<float> fp = random_vec(static_cast<std::size_t>(out_dim) * in_dim, seed, 0.08f);
        QuantizedMatrixQ8 qm = quantize_fp32_to_q8_0(fp.data(), out_dim, in_dim);
        const std::size_t qs_bytes = static_cast<std::size_t>(out_dim) * qm.padded_in_dim;
        const std::size_t sc_off = align64(qs_bytes);
        const std::size_t sc_bytes = static_cast<std::size_t>(out_dim) * qm.groups_per_row * sizeof(float);
        std::vector<uint8_t> raw(sc_off + sc_bytes, 0);
        std::memcpy(raw.data(), qm.qs.get(), qs_bytes);
        std::memcpy(raw.data() + sc_off, qm.scales.get(), sc_bytes);
        items.push_back({name, MinfDType::Q8_0, {out_dim, in_dim}, std::move(raw)});
    };

    add_q8("model.embed_tokens.weight", vocab, dim, 3001);
    add_fp32("model.layers.0.input_layernorm.weight", {dim}, 3002, true);
    add_q8("model.layers.0.self_attn.q_proj.weight", dim, dim, 3003);
    add_q8("model.layers.0.self_attn.k_proj.weight", kv_dim, dim, 3004);
    add_q8("model.layers.0.self_attn.v_proj.weight", kv_dim, dim, 3005);
    add_fp32("model.layers.0.self_attn.q_proj.bias", {dim}, 3006);
    add_fp32("model.layers.0.self_attn.k_proj.bias", {kv_dim}, 3007);
    add_fp32("model.layers.0.self_attn.v_proj.bias", {kv_dim}, 3008);
    add_q8("model.layers.0.self_attn.o_proj.weight", dim, dim, 3009);
    add_fp32("model.layers.0.post_attention_layernorm.weight", {dim}, 3010, true);
    add_q8("model.layers.0.mlp.gate_proj.weight", hidden, dim, 3011);
    add_q8("model.layers.0.mlp.up_proj.weight", hidden, dim, 3012);
    add_q8("model.layers.0.mlp.down_proj.weight", dim, hidden, 3013);
    add_fp32("model.norm.weight", {dim}, 3014, true);

    uint64_t cur_off = align64(sizeof(MinfHeader) + items.size() * sizeof(MinfTensorEntry));
    std::vector<MinfTensorEntry> entries(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        MinfTensorEntry e{};
        std::strncpy(e.name, items[i].name.c_str(), sizeof(e.name) - 1);
        e.dtype = static_cast<uint32_t>(items[i].dtype);
        e.ndim = static_cast<uint32_t>(items[i].shape.size());
        for (std::size_t d = 0; d < items[i].shape.size(); ++d) e.shape[d] = items[i].shape[d];
        e.offset = cur_off;
        e.nbytes = items[i].bytes.size();
        e.crc32 = compute_crc32(items[i].bytes.data(), items[i].bytes.size());
        entries[i] = e;
        cur_off = align64(cur_off + e.nbytes);
    }

    MinfHeader hdr{};
    hdr.magic = kMinfMagic;
    hdr.version = kMinfVersionV2;
    hdr.dim = dim;
    hdr.hidden_dim = hidden;
    hdr.n_layers = n_layers;
    hdr.n_heads = n_heads;
    hdr.n_kv_heads = n_kv_heads;
    hdr.vocab_size = vocab;
    hdr.max_seq_len = max_seq;
    hdr.rms_norm_eps = 1e-6f;
    hdr.rope_theta = 1000000.0f;
    hdr.quant_mode = static_cast<uint32_t>(QuantType::Q8_0);
    hdr.tie_word_embeddings = 1;
    hdr.flags = kMinfFlagHasQKVBias;
    hdr.tensor_count = static_cast<uint32_t>(items.size());

    {
        std::ofstream out(tmp_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(entries.data()), entries.size() * sizeof(MinfTensorEntry));
        for (std::size_t i = 0; i < items.size(); ++i) {
            const uint64_t pos = static_cast<uint64_t>(out.tellp());
            if (entries[i].offset > pos) {
                std::vector<char> zeros(static_cast<std::size_t>(entries[i].offset - pos), 0);
                out.write(zeros.data(), zeros.size());
            }
            out.write(reinterpret_cast<const char*>(items[i].bytes.data()), static_cast<std::streamsize>(items[i].bytes.size()));
        }
    }

    MinfInspectReport rep = LlamaModel::inspect_minf_v2(tmp_path.string());
    CHECK_TRUE(rep.all_valid, "inspect_minf_v2 failed on Q8_0 v2 fixture");

    {
        auto model = LlamaModel::load_from_minf(tmp_path.string(), BackendType::AVX2_INT8, true);
        CHECK_TRUE(model->is_q8_only(), "expected q8_only_ == true");
        PagedKVCacheManager kv1(model->config(), 8), kv2(model->config(), 8);
        kv1.allocate_sequence(0);
        kv2.allocate_sequence(0);

        std::vector<int32_t> prompt = {2, 5, 9, 14};
        std::vector<float> logits_p(vocab), logits_s(vocab);
        CHECK_TRUE(model->forward_prefill(0, prompt, 0, kv1, logits_p.data()), "offline Q8 prefill failed");
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            CHECK_TRUE(model->forward_token(0, prompt[i], static_cast<int32_t>(i), kv2, logits_s.data()), "offline Q8 token failed");
        }
        double err = max_abs_diff(logits_p.data(), logits_s.data(), vocab);
        CHECK_TRUE(err < 1e-4, "offline Q8 prefill vs sequential mismatch: " + std::to_string(err));
    }

    std::filesystem::remove(tmp_path);
    std::cout << "  [PASS] test_offline_q8_minf_v2\n";
}

void test_paged_kv_telemetry_conservation() {
    g_tests_run++;
    ModelConfig cfg{};
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 128;
    cfg.max_seq_len = 128;

    PagedKVCacheManager kv(cfg, 16);
    CHECK_TRUE(kv.allocate_sequence(0), "alloc seq 0");
    std::vector<float> dummy_k(cfg.kv_dim(), 0.5f), dummy_v(cfg.kv_dim(), 0.5f);
    for (int i = 0; i < 20; ++i) {
        int32_t blk = -1, off = 0;
        CHECK_TRUE(kv.append_token_slot(0, blk, off), "append seq 0");
        kv.write_kv(0, blk, off, dummy_k.data(), dummy_v.data());
    }
    CHECK_TRUE(kv.fork_sequence(0, 1), "fork 0 -> 1");
    CHECK_TRUE(kv.fork_sequence(0, 2), "fork 0 -> 2");

    KVTelemetry t1 = kv.telemetry();
    CHECK_TRUE(t1.used_blocks == 2, "expected 2 shared physical blocks");
    CHECK_TRUE(t1.physical_used_slots == 20, "expected 20 deduplicated physical slots");
    CHECK_TRUE(t1.physical_utilization <= 1.0 && t1.memory_utilization <= 1.0,
               "physical utilization must never exceed 1.0 on shared prefixes");
    CHECK_TRUE(std::abs(t1.physical_utilization - (20.0 / 32.0)) < 1e-9,
               "expected exact 20/32 physical utilization");
    CHECK_TRUE(t1.logical_tokens == 60, "expected 60 logical tokens across 3 sequences");
    CHECK_TRUE(t1.logical_blocks_without_sharing == 6, "expected 6 logical blocks without sharing");
    CHECK_TRUE(t1.prefix_sharing_saved_blocks == 4, "expected 4 saved physical blocks");

    // Append to seq 1 triggers CoW on shared partial tail block (offset = 4 != 0)
    int32_t blk1 = -1, off1 = 0;
    CHECK_TRUE(kv.append_token_slot(1, blk1, off1), "CoW append seq 1");
    KVTelemetry t2 = kv.telemetry();
    CHECK_TRUE(t2.cow_copies == 1, "expected 1 CoW copy");
    CHECK_TRUE(t2.used_blocks == 3, "expected 3 physical blocks after CoW");
    CHECK_TRUE(t2.physical_used_slots == 25, "expected 16 + 4 + 5 = 25 physical slots");
    CHECK_TRUE(t2.physical_utilization <= 1.0 && t2.memory_utilization <= 1.0,
               "physical utilization after CoW must stay <= 1.0");
    CHECK_TRUE(t2.logical_tokens == 61, "expected 61 logical tokens");
    CHECK_TRUE(t2.prefix_sharing_saved_blocks == 3, "expected 3 saved physical blocks after CoW");

    kv.free_sequence(0);
    kv.free_sequence(1);
    kv.free_sequence(2);
    CHECK_TRUE(kv.free_blocks() == kv.total_blocks(), "all blocks freed");
    std::cout << "  [PASS] test_paged_kv_telemetry_conservation\n";
}

void test_batched_decode_and_scheduler_parity() {
    g_tests_run++;
    ModelConfig cfg{};
    cfg.dim = 128;
    cfg.hidden_dim = 256;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 128;
    cfg.max_seq_len = 128;

    auto model = LlamaModel::create_synthetic(cfg, 123, BackendType::AVX2_FP32, true);
    const std::vector<int32_t> shared_prefix = {
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71
    }; // 18 tokens: 1 full block + 2 partial tokens -> tests CoW tail isolation!

    std::vector<InferenceRequest> base_reqs;
    for (int i = 0; i < 10; ++i) {
        InferenceRequest r;
        r.req_id = i + 1;
        if (i < 4) {
            r.prompt_tokens = shared_prefix;
            for (int k = 0; k < 5 + i * 2; ++k) {
                r.prompt_tokens.push_back((17 + i * 9 + k * 5) % (cfg.vocab_size - 4) + 2);
            }
            r.max_new_tokens = 12 - i;
        } else {
            const int plen = 22 + (i % 3) * 7;
            for (int k = 0; k < plen; ++k) {
                r.prompt_tokens.push_back((5 + i * 13 + k * 7) % (cfg.vocab_size - 4) + 2);
            }
            r.max_new_tokens = 6 + (i % 4) * 4;
        }
        r.eos_token_id = -1;
        base_reqs.push_back(r);
    }

    for (BackendType bk : {BackendType::AVX2_FP32, BackendType::AVX2_INT8}) {
        model->set_backend(bk);

        // 1. Direct forward_batch_decode logits equivalence vs serial forward_token
        {
            PagedKVCacheManager kv_b(cfg, 16), kv_s(cfg, 16);
            std::vector<std::vector<int32_t>> prompts = {
                {2, 5, 9, 13},
                {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67},
                {4, 8, 12, 16, 20, 24, 28, 32, 36}
            };
            std::vector<int32_t> seq_ids = {10, 20, 30};
            std::vector<int32_t> next_tok = {14, 18, 22};
            std::vector<int32_t> pos(3);
            std::vector<float> logits_serial(static_cast<std::size_t>(3) * cfg.vocab_size);
            std::vector<float> logits_batch(static_cast<std::size_t>(3) * cfg.vocab_size);

            for (std::size_t i = 0; i < 3; ++i) {
                CHECK_TRUE(kv_s.allocate_sequence(seq_ids[i]), "alloc serial seq");
                CHECK_TRUE(kv_b.allocate_sequence(seq_ids[i]), "alloc batch seq");
                std::vector<float> tmp(cfg.vocab_size);
                CHECK_TRUE(model->forward_prefill(seq_ids[i], prompts[i], 0, kv_s, tmp.data()), "prefill s");
                CHECK_TRUE(model->forward_prefill(seq_ids[i], prompts[i], 0, kv_b, tmp.data()), "prefill b");
                pos[i] = static_cast<int32_t>(prompts[i].size());
                CHECK_TRUE(model->forward_token(
                    seq_ids[i], next_tok[i], pos[i], kv_s, logits_serial.data() + i * cfg.vocab_size),
                    "serial forward_token failed");
            }
            CHECK_TRUE(model->forward_batch_decode(seq_ids, next_tok, pos, kv_b, logits_batch.data()),
                       "forward_batch_decode failed");
            const double diff = max_abs_diff(logits_serial.data(), logits_batch.data(), 3 * cfg.vocab_size);
            CHECK_TRUE(diff < 1e-4, "batch decode logits vs serial mismatch: " + std::to_string(diff));
        }

        // 2. Compute standalone serial greedy baseline per request
        Sampler greedy(SamplerConfig{0.0f, 0, 1.0f, 42});
        std::vector<std::vector<int32_t>> ref_outputs(base_reqs.size());
        {
            PagedKVCacheManager kv_ref(cfg, 32);
            std::vector<float> logits(cfg.vocab_size);
            for (std::size_t i = 0; i < base_reqs.size(); ++i) {
                const auto& r = base_reqs[i];
                CHECK_TRUE(kv_ref.allocate_sequence(1), "ref alloc");
                CHECK_TRUE(model->forward_prefill(1, r.prompt_tokens, 0, kv_ref, logits.data()), "ref prefill");
                int32_t tok = greedy.sample(logits.data(), cfg.vocab_size);
                ref_outputs[i].push_back(tok);
                for (int32_t s = 1; s < r.max_new_tokens; ++s) {
                    const int32_t p = static_cast<int32_t>(r.prompt_tokens.size()) + s - 1;
                    CHECK_TRUE(model->forward_token(1, tok, p, kv_ref, logits.data()), "ref decode");
                    tok = greedy.sample(logits.data(), cfg.vocab_size);
                    ref_outputs[i].push_back(tok);
                }
                kv_ref.free_sequence(1);
            }
        }

        // 3. Tight KV budget (12 blocks) forcing CoW + Preemption + Continuous Batched Decode
        {
            PagedKVCacheManager kv_cb(cfg, 12);
            ContinuousBatchScheduler sched(4);
            CHECK_TRUE(sched.register_shared_prefix(shared_prefix, *model, kv_cb, -1),
                       "register_shared_prefix failed");
            BatchRunMetrics m = sched.run_all(base_reqs, *model, kv_cb, greedy);
            sched.clear_shared_prefix(kv_cb);

            CHECK_TRUE(m.completed_requests == static_cast<int32_t>(base_reqs.size()),
                       "not all requests completed");
            CHECK_TRUE(m.peak_physical_utilization <= 1.0,
                       "scheduler peak physical utilization exceeded 1.0");
            CHECK_TRUE(m.peak_saved_blocks > 0, "expected prefix sharing saved blocks > 0");
            CHECK_TRUE(kv_cb.free_blocks() == kv_cb.total_blocks(), "leaked KV blocks after CB run");

            std::unordered_map<int32_t, std::vector<int32_t>> actual;
            for (const auto& f : sched.finished_requests()) {
                actual[f.req_id] = f.generated_tokens;
            }
            for (std::size_t i = 0; i < base_reqs.size(); ++i) {
                CHECK_TRUE(actual[base_reqs[i].req_id] == ref_outputs[i],
                           "CB parity mismatch for req_id " + std::to_string(base_reqs[i].req_id));
            }
        }
    }

    std::cout << "  [PASS] test_batched_decode_and_scheduler_parity\n";
}

void test_llama3_rope_and_tokenizer_profile() {
    g_tests_run++;

    // 1. Verify Llama-3 piecewise wavelength RoPE scaling matches HuggingFace _compute_llama3_parameters
    RopeScalingConfig rs{};
    rs.enabled = true;
    rs.factor = 32.0f;
    rs.low_freq_factor = 1.0f;
    rs.high_freq_factor = 4.0f;
    rs.original_max_position_embeddings = 8192.0f;

    const auto scaled = LlamaModel::compute_rope_inv_freq(64, 500000.0f, rs);
    const auto base   = LlamaModel::compute_rope_inv_freq(64, 500000.0f, RopeScalingConfig{});
    CHECK_TRUE(scaled.size() == 32 && base.size() == 32, "expected 32 RoPE frequency bins");

    constexpr double kTwoPi = 2.0 * 3.14159265358979323846;
    const double low_w  = 8192.0 / 1.0;
    const double high_w = 8192.0 / 4.0;
    bool saw_high = false, saw_mid = false, saw_low = false;
    for (int32_t i = 0; i < 32; ++i) {
        const double w = kTwoPi / base[i];
        double expected = base[i];
        if (w > low_w) {
            expected = base[i] / 32.0;
            saw_low = true;
        } else if (w >= high_w) {
            const double smooth = (8192.0 / w - 1.0) / (4.0 - 1.0);
            expected = (1.0 - smooth) * (base[i] / 32.0) + smooth * base[i];
            saw_mid = true;
        } else {
            saw_high = true;
        }
        CHECK_TRUE(std::fabs(scaled[i] - expected) < 1e-12,
                   "Llama-3 RoPE scaling mismatch at bin " + std::to_string(i));
    }
    CHECK_TRUE(saw_high && saw_mid && saw_low, "test must exercise high/mid/low RoPE zones");

    // 2. Verify TokenizerProfile::LLAMA3 skips NFC, splits \p{N}{1,3}, and detects Llama-3 EOS tokens
    auto build_byte_vocab = [](int32_t extra_tokens) {
        std::vector<std::string> vocab;
        vocab.reserve(256 + extra_tokens);
        auto push_cp = [](uint32_t cp, std::string& out) {
            if (cp < 0x80) {
                out.push_back(static_cast<char>(cp));
            } else {
                out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        };
        uint32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            std::string sym;
            push_cp(direct ? static_cast<uint32_t>(b) : next_cp++, sym);
            vocab.push_back(std::move(sym));
        }
        for (int e = 0; e < extra_tokens; ++e) {
            vocab.push_back("<extra_" + std::to_string(e) + ">");
        }
        return vocab;
    };

    // Add byte-level merges so "202" and "2026" can merge only within pre-tokenizer pieces
    auto vocab = build_byte_vocab(4);
    const std::vector<std::pair<std::string, int32_t>> specials = {
        {"<|begin_of_text|>", 256},
        {"<|end_of_text|>",   257},
        {"<|eot_id|>",        258},
        {"<|eom_id|>",        259},
    };
    std::vector<std::string> merges;
    vocab.push_back("20");
    vocab.push_back("202");
    vocab.push_back("2026");
    vocab.push_back("\xC3\xA9"); // U+00E9 precomposed é
    merges.push_back("2 0");
    merges.push_back("20 2");
    merges.push_back("202 6");

    Tokenizer tok_q(static_cast<int32_t>(vocab.size()));
    tok_q.load_bpe(vocab, merges, specials, TokenizerProfile::QWEN2);
    Tokenizer tok_l(static_cast<int32_t>(vocab.size()));
    tok_l.load_bpe(vocab, merges, specials, TokenizerProfile::LLAMA3);

    // "2026": Qwen2 (\p{N}) emits 4 single-digit tokens; Llama-3 (\p{N}{1,3}) merges "202" + "6" (2 tokens)
    const auto q_nums = tok_q.encode("2026");
    const auto l_nums = tok_l.encode("2026");
    CHECK_TRUE(q_nums.size() == 4, "QWEN2 must split '2026' into 4 single digits");
    CHECK_TRUE(l_nums.size() == 2, "LLAMA3 must split '2026' as '202'+'6' (2 tokens)");
    CHECK_TRUE(tok_l.decode(l_nums[0]) == "202" && tok_l.decode(l_nums[1]) == "6",
               "LLAMA3 digit chunk mismatch");

    // NFD "e\u0301" (3 UTF-8 bytes) vs NFC "\u00e9" (2 UTF-8 bytes): LLAMA3 skips NFC so lengths stay distinct
    const auto q_nfd = tok_q.encode("e\xcc\x81");
    const auto q_nfc = tok_q.encode("\xc3\xa9");
    const auto l_nfd = tok_l.encode("e\xcc\x81");
    const auto l_nfc = tok_l.encode("\xc3\xa9");
    CHECK_TRUE(q_nfd == q_nfc, "QWEN2 must normalize NFD to NFC");
    CHECK_TRUE(l_nfd.size() == 3 && l_nfc.size() == 2 && l_nfd != l_nfc,
               "LLAMA3 must skip NFC normalization");

    // Dynamic EOS detection
    CHECK_TRUE(tok_l.is_eos_token(257) && tok_l.is_eos_token(258), "LLAMA3 EOS tokens not detected");
    CHECK_TRUE(tok_l.is_eos_token(259), "LLAMA3 <|eom_id|> EOS token not detected");
    CHECK_TRUE(!tok_l.is_eos_token(256), "BOS must not be treated as EOS");

    // 3. Round-trip .minf v2 with kMinfFlagLlama3Rope | kMinfFlagLlama3Tokenizer + model.rope_scaling
    const std::filesystem::path tmp_path = std::filesystem::temp_directory_path() / "mini_infer_llama3_test.minf";
    const int32_t dim = 64, hidden = 128, n_layers = 1, n_heads = 2, n_kv_heads = 1, vocab_sz = 32, max_seq = 64;
    struct TmpItem { std::string name; MinfDType dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };
    std::vector<TmpItem> items;
    auto add_f32 = [&](const std::string& name, const std::vector<float>& vals, const std::vector<int64_t>& shape) {
        TmpItem it{name, MinfDType::FP32, shape, std::vector<uint8_t>(vals.size() * sizeof(float))};
        std::memcpy(it.bytes.data(), vals.data(), it.bytes.size());
        items.push_back(std::move(it));
    };
    add_f32("model.embed_tokens.weight", std::vector<float>(vocab_sz * dim, 0.01f), {vocab_sz, dim});
    add_f32("model.layers.0.input_layernorm.weight", std::vector<float>(dim, 1.0f), {dim});
    add_f32("model.layers.0.self_attn.q_proj.weight", std::vector<float>(dim * dim, 0.01f), {dim, dim});
    add_f32("model.layers.0.self_attn.k_proj.weight", std::vector<float>(dim * dim / 2, 0.01f), {dim / 2, dim});
    add_f32("model.layers.0.self_attn.v_proj.weight", std::vector<float>(dim * dim / 2, 0.01f), {dim / 2, dim});
    add_f32("model.layers.0.self_attn.o_proj.weight", std::vector<float>(dim * dim, 0.01f), {dim, dim});
    add_f32("model.layers.0.post_attention_layernorm.weight", std::vector<float>(dim, 1.0f), {dim});
    add_f32("model.layers.0.mlp.gate_proj.weight", std::vector<float>(hidden * dim, 0.01f), {hidden, dim});
    add_f32("model.layers.0.mlp.up_proj.weight", std::vector<float>(hidden * dim, 0.01f), {hidden, dim});
    add_f32("model.layers.0.mlp.down_proj.weight", std::vector<float>(dim * hidden, 0.01f), {dim, hidden});
    add_f32("model.norm.weight", std::vector<float>(dim, 1.0f), {dim});
    add_f32("model.rope_scaling", {32.0f, 1.0f, 4.0f, 8192.0f}, {4});

    auto align64 = [](uint64_t x) -> uint64_t { return (x + 63u) & ~63u; };
    uint64_t off = align64(sizeof(MinfHeader) + items.size() * sizeof(MinfTensorEntry));
    std::vector<MinfTensorEntry> entries(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        MinfTensorEntry e{};
        std::strncpy(e.name, items[i].name.c_str(), sizeof(e.name) - 1);
        e.dtype = static_cast<uint32_t>(items[i].dtype);
        e.ndim = static_cast<uint32_t>(items[i].shape.size());
        for (std::size_t d = 0; d < items[i].shape.size(); ++d) e.shape[d] = items[i].shape[d];
        e.offset = off;
        e.nbytes = items[i].bytes.size();
        e.crc32 = compute_crc32(items[i].bytes.data(), items[i].bytes.size());
        entries[i] = e;
        off = align64(off + e.nbytes);
    }

    MinfHeader hdr{};
    static_assert(sizeof(MinfHeader) == 64, "MinfHeader size must remain 64 bytes");
    hdr.magic = kMinfMagic;
    hdr.version = kMinfVersionV2;
    hdr.dim = dim;
    hdr.hidden_dim = hidden;
    hdr.n_layers = n_layers;
    hdr.n_heads = n_heads;
    hdr.n_kv_heads = n_kv_heads;
    hdr.vocab_size = vocab_sz;
    hdr.max_seq_len = max_seq;
    hdr.rms_norm_eps = 1e-5f;
    hdr.rope_theta = 500000.0f;
    hdr.quant_mode = static_cast<uint32_t>(QuantType::NONE_FP32);
    hdr.tie_word_embeddings = 1;
    hdr.flags = kMinfFlagLlama3Rope | kMinfFlagLlama3Tokenizer;
    hdr.tensor_count = static_cast<uint32_t>(items.size());
    {
        std::ofstream out(tmp_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(entries.data()), entries.size() * sizeof(MinfTensorEntry));
        for (std::size_t i = 0; i < items.size(); ++i) {
            const uint64_t pos = static_cast<uint64_t>(out.tellp());
            if (entries[i].offset > pos) {
                std::vector<char> zeros(static_cast<std::size_t>(entries[i].offset - pos), 0);
                out.write(zeros.data(), zeros.size());
            }
            out.write(reinterpret_cast<const char*>(items[i].bytes.data()), static_cast<std::streamsize>(items[i].bytes.size()));
        }
    }

    MinfInspectReport rep = LlamaModel::inspect_minf_v2(tmp_path.string());
    CHECK_TRUE(rep.all_valid, "inspect_minf_v2 failed on Llama-3 fixture");
    {
        auto m = LlamaModel::load_from_minf(tmp_path.string(), BackendType::AVX2_FP32, false);
        CHECK_TRUE(m->rope_scaling().enabled, "rope_scaling must be enabled");
        CHECK_TRUE(std::fabs(m->rope_scaling().factor - 32.0f) < 1e-6f, "rope_scaling factor mismatch");
        CHECK_TRUE(std::fabs(m->rope_scaling().original_max_position_embeddings - 8192.0f) < 1e-3f,
                   "rope_scaling orig_ctx mismatch");
    }
    std::filesystem::remove(tmp_path);
    std::cout << "  [PASS] test_llama3_rope_and_tokenizer_profile\n";
}

uint32_t crc32_bitwise_ref(const uint8_t* data, std::size_t len) noexcept {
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

void test_online_softmax_and_fp16_kv_cache() {
    g_tests_run++;

    // 1. Verify constexpr lookup-table CRC32 matches IEEE test vector and bitwise reference bit-exact
    const char* vec = "123456789";
    CHECK_TRUE(compute_crc32(reinterpret_cast<const uint8_t*>(vec), 9) == 0xCBF43926u,
               "CRC32 standard vector mismatch");
    std::mt19937 rng_crc(10001);
    std::vector<uint8_t> crc_buf(4096);
    for (auto& b : crc_buf) b = static_cast<uint8_t>(rng_crc() & 0xFFu);
    CHECK_TRUE(compute_crc32(crc_buf.data(), crc_buf.size()) ==
               crc32_bitwise_ref(crc_buf.data(), crc_buf.size()),
               "CRC32 table != bitwise reference");

    // 2. Single-pass Online Softmax accuracy (< 1e-5) and ZERO Arena scratch usage
    ModelConfig cfg;
    cfg.dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.kv_block_size = 16;
    cfg.max_seq_len = 256;
    cfg.kv_dtype = KVDType::FP32;

    const int32_t seq_len = 97; // spans 7 physical blocks (6 full + 1 partial)
    const int32_t kv_dim = cfg.kv_dim();
    auto k_all = random_vec(static_cast<std::size_t>(seq_len) * kv_dim, 10101, 1.5f);
    auto v_all = random_vec(static_cast<std::size_t>(seq_len) * kv_dim, 10102, 1.0f);
    auto q = random_vec(cfg.dim, 10103, 1.5f);

    std::vector<float> dense_out(cfg.dim);
    dense_attention_reference(dense_out.data(), q.data(), k_all.data(), v_all.data(),
                              seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim());

    PagedKVCacheManager kv_f32(cfg, 16);
    CHECK_TRUE(kv_f32.allocate_sequence(1), "kv_f32 alloc failed");
    for (int32_t t = 0; t < seq_len; ++t) {
        int32_t blk = -1, off = 0;
        CHECK_TRUE(kv_f32.append_token_slot(1, blk, off), "kv_f32 append failed");
        kv_f32.write_kv(0, blk, off,
                        k_all.data() + static_cast<std::size_t>(t) * kv_dim,
                        v_all.data() + static_cast<std::size_t>(t) * kv_dim);
    }

    ArenaAllocator scratch(1024 * 1024);
    std::vector<float> out_naive(cfg.dim), out_avx(cfg.dim), out_batch(cfg.dim);
    kv_f32.paged_attention_decode(1, 0, q.data(), out_naive.data(), false, &scratch);
    kv_f32.paged_attention_decode(1, 0, q.data(), out_avx.data(), true, &scratch);
    kv_f32.paged_attention_batch_decode({1}, 0, q.data(), out_batch.data(), true, &scratch);

    CHECK_TRUE(scratch.peak_bytes() == 0, "Online Softmax must allocate 0 bytes in Arena");
    CHECK_TRUE(max_abs_diff(dense_out.data(), out_naive.data(), cfg.dim) < 1e-5,
               "Online Softmax naive FP32 != dense");
    CHECK_TRUE(max_abs_diff(dense_out.data(), out_avx.data(), cfg.dim) < 1e-5,
               "Online Softmax AVX2 FP32 != dense");
    CHECK_TRUE(max_abs_diff(dense_out.data(), out_batch.data(), cfg.dim) < 1e-5,
               "Online Softmax batch FP32 != dense");
    kv_f32.free_sequence(1);

    // 3. F16C FP16 KV Cache: exact 2x memory reduction, accuracy < 5e-3, AVX2 vs naive, CoW isolation
    ModelConfig cfg_f16 = cfg;
    cfg_f16.kv_dtype = KVDType::FP16;
    PagedKVCacheManager kv_f16(cfg_f16, 16);
    CHECK_TRUE(kv_f16.bytes_per_block() * 2 == kv_f32.bytes_per_block(),
               "FP16 KV block bytes must be exactly half of FP32");
    CHECK_TRUE(kv_f16.bytes_per_token() * 2 == kv_f32.bytes_per_token(),
               "FP16 KV token bytes must be exactly half of FP32");

    CHECK_TRUE(kv_f16.allocate_sequence(2), "kv_f16 alloc failed");
    for (int32_t t = 0; t < seq_len; ++t) {
        int32_t blk = -1, off = 0;
        CHECK_TRUE(kv_f16.append_token_slot(2, blk, off), "kv_f16 append failed");
        kv_f16.write_kv(0, blk, off,
                        k_all.data() + static_cast<std::size_t>(t) * kv_dim,
                        v_all.data() + static_cast<std::size_t>(t) * kv_dim);
    }
    std::vector<float> f16_naive(cfg.dim), f16_avx(cfg.dim);
    scratch.reset();
    kv_f16.paged_attention_decode(2, 0, q.data(), f16_naive.data(), false, &scratch);
    kv_f16.paged_attention_decode(2, 0, q.data(), f16_avx.data(), true, &scratch);
    CHECK_TRUE(scratch.peak_bytes() == 0, "FP16 Online Softmax must allocate 0 bytes in Arena");
    CHECK_TRUE(max_abs_diff(dense_out.data(), f16_avx.data(), cfg.dim) < 5e-3,
               "FP16 KV attention error vs dense exceeded 5e-3");
    CHECK_TRUE(max_abs_diff(f16_naive.data(), f16_avx.data(), cfg.dim) < 1e-5,
               "FP16 KV AVX2 != naive");

    // Verify fork + CoW under FP16 preserves parent/child bytes cleanly
    CHECK_TRUE(kv_f16.fork_sequence(2, 3), "FP16 fork failed");
    int32_t c_blk = -1, c_off = 0, p_blk = -1, p_off = 0;
    CHECK_TRUE(kv_f16.append_token_slot(3, c_blk, c_off), "FP16 child CoW append failed");
    CHECK_TRUE(kv_f16.cow_copy_count() == 1, "FP16 CoW copy did not trigger");
    std::vector<float> ck(kv_dim, 12.5f), cv(kv_dim, -7.25f);
    kv_f16.write_kv(0, c_blk, c_off, ck.data(), cv.data());
    CHECK_TRUE(kv_f16.append_token_slot(2, p_blk, p_off), "FP16 parent append failed");
    std::vector<float> pk(kv_dim, -3.5f), pv(kv_dim, 4.0f);
    kv_f16.write_kv(0, p_blk, p_off, pk.data(), pv.data());
    CHECK_TRUE(c_blk != p_blk, "FP16 CoW blocks must diverge");

    std::vector<float> out_c(cfg.dim), out_p(cfg.dim);
    kv_f16.paged_attention_decode(3, 0, q.data(), out_c.data(), true);
    kv_f16.paged_attention_decode(2, 0, q.data(), out_p.data(), true);
    CHECK_TRUE(max_abs_diff(out_c.data(), out_p.data(), cfg.dim) > 1e-2,
               "FP16 CoW child and parent attention outputs should diverge");

    kv_f16.free_sequence(2);
    kv_f16.free_sequence(3);
    CHECK_TRUE(kv_f16.free_blocks() == 16 && kv_f16.used_blocks() == 0, "FP16 KV leaked blocks");

    std::cout << "  [PASS] test_online_softmax_and_fp16_kv_cache\n";
}

void test_auto_block_hash_prefix_cache_lru() {
    g_tests_run++;

    ModelConfig cfg;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 128;
    cfg.max_seq_len = 256;
    cfg.kv_block_size = 16;

    auto model = LlamaModel::create_synthetic(cfg, 10201, BackendType::AVX2_FP32, false);
    const int32_t total_blocks = 8; // 128 token slots total
    PagedKVCacheManager kv(cfg, total_blocks);
    kv.set_prefix_caching(true);

    auto check_conservation = [&]() {
        const KVTelemetry t = kv.telemetry();
        CHECK_TRUE(t.used_blocks + t.free_blocks + t.evictable_blocks == t.total_blocks,
                   "APC block conservation violated: used+free+evictable != total");
        CHECK_TRUE(t.physical_utilization <= 1.0 + 1e-9,
                   "APC physical_utilization > 1.0");
    };

    // Two distinct 32-token system prefixes (2 full blocks each)
    std::vector<int32_t> sys_a, sys_b;
    for (int i = 0; i < 32; ++i) {
        sys_a.push_back(1 + (i % 40));
        sys_b.push_back(50 + (i % 40));
    }
    std::vector<int32_t> prompt_a1 = sys_a;
    prompt_a1.insert(prompt_a1.end(), {10, 11, 12, 13, 14}); // 37 tokens
    std::vector<int32_t> prompt_a2 = sys_a;
    prompt_a2.insert(prompt_a2.end(), {20, 21, 22, 23});     // 36 tokens
    std::vector<int32_t> prompt_b1 = sys_b;
    prompt_b1.insert(prompt_b1.end(), {30, 31, 32, 33, 34}); // 37 tokens

    std::vector<float> logits_a1_cold(cfg.vocab_size), logits_a1_exact(cfg.vocab_size);
    std::vector<float> logits_a2_ref(cfg.vocab_size), logits_a2_apc(cfg.vocab_size);

    // Cold reference without APC for prompt_a2
    {
        PagedKVCacheManager kv_ref(cfg, total_blocks);
        CHECK_TRUE(kv_ref.allocate_sequence(99), "ref alloc failed");
        CHECK_TRUE(model->forward_prefill(99, prompt_a2, 0, kv_ref, logits_a2_ref.data()), "ref prefill failed");
        kv_ref.free_sequence(99);
    }

    // 1. Run prompt_a1 -> seals 2 full blocks for sys_a; free -> moves to evictable_lru_
    CHECK_TRUE(kv.allocate_sequence(1), "seq 1 alloc failed");
    CHECK_TRUE(kv.match_or_fork_prefix(1, prompt_a1) == 0, "cold match must be 0");
    CHECK_TRUE(model->forward_prefill(1, prompt_a1, 0, kv, logits_a1_cold.data()), "a1 prefill failed");
    check_conservation();
    kv.free_sequence(1);
    check_conservation();
    CHECK_TRUE(kv.evictable_blocks() == 2, "expected 2 evictable blocks for sys_a");
    CHECK_TRUE(kv.used_blocks() == 0, "used_blocks must be 0 after freeing seq 1");

    // 2. Run prompt_a2 -> resurrects both cached blocks of sys_a from LRU!
    CHECK_TRUE(kv.allocate_sequence(2), "seq 2 alloc failed");
    const int32_t hit_a2 = kv.match_or_fork_prefix(2, prompt_a2);
    CHECK_TRUE(hit_a2 == 32, "expected 32-token APC hit for sys_a");
    CHECK_TRUE(kv.evictable_blocks() == 0 && kv.used_blocks() == 2, "LRU resurrection accounting mismatch");
    std::vector<int32_t> suffix_a2(prompt_a2.begin() + hit_a2, prompt_a2.end());
    CHECK_TRUE(model->forward_prefill(2, suffix_a2, hit_a2, kv, logits_a2_apc.data()), "a2 suffix prefill failed");
    CHECK_TRUE(max_abs_diff(logits_a2_ref.data(), logits_a2_apc.data(), cfg.vocab_size) < 1e-5,
               "APC resurrected logits != cold reference");
    check_conservation();
    kv.free_sequence(2);
    check_conservation();

    // 3. 100% full-block match boundary: prompt_len == 32 MUST leave >= 1 token for forward logits!
    CHECK_TRUE(kv.allocate_sequence(3), "seq 3 alloc failed");
    const int32_t hit_exact = kv.match_or_fork_prefix(3, sys_a);
    CHECK_TRUE(hit_exact == 16, "exact 2-block prompt must match at most 16 tokens (leave >= 1 for logits)");
    std::vector<int32_t> rem_exact(sys_a.begin() + hit_exact, sys_a.end());
    CHECK_TRUE(model->forward_prefill(3, rem_exact, hit_exact, kv, logits_a1_exact.data()), "exact boundary prefill failed");
    check_conservation();
    kv.free_sequence(3);
    check_conservation();

    // 4. Fill remaining pool with sys_b and force LRU eviction of oldest blocks
    CHECK_TRUE(kv.allocate_sequence(4), "seq 4 alloc failed");
    CHECK_TRUE(kv.match_or_fork_prefix(4, prompt_b1) == 0, "sys_b should miss initially");
    CHECK_TRUE(model->forward_prefill(4, prompt_b1, 0, kv, logits_a1_cold.data()), "b1 prefill failed");
    check_conservation();
    kv.free_sequence(4);
    check_conservation();
    CHECK_TRUE(kv.evictable_blocks() == 4, "expected 4 evictable blocks (sys_a + sys_b)");

    // Allocate a long 100-token unique prompt (7 blocks): 4 free + 3 LRU evicted -> 1 newest block remains
    std::vector<int32_t> long_u;
    for (int i = 0; i < 100; ++i) long_u.push_back(90 + (i % 30));
    CHECK_TRUE(kv.can_allocate_blocks(7), "can_allocate_blocks must include evictable LRU blocks");
    CHECK_TRUE(kv.allocate_sequence(5), "seq 5 alloc failed");
    CHECK_TRUE(model->forward_prefill(5, long_u, 0, kv, logits_a1_cold.data()), "long_u prefill failed");
    check_conservation();
    CHECK_TRUE(kv.evictable_blocks() == 1, "expected 3 oldest LRU blocks evicted and 1 remaining");
    CHECK_TRUE(kv.estimate_prefix_match(prompt_a1).matched_blocks == 0,
               "oldest sys_a prefix must have been evicted before newer sys_b");
    kv.free_sequence(5);
    check_conservation();

    // Disabling APC flushes everything back to free_list_
    kv.set_prefix_caching(false);
    CHECK_TRUE(kv.evictable_blocks() == 0 && kv.free_blocks() == total_blocks && kv.used_blocks() == 0,
               "disabling APC must flush LRU back to free_list");

    std::cout << "  [PASS] test_auto_block_hash_prefix_cache_lru\n";
}

void test_scheduler_chunked_prefill_and_per_request_sampling() {
    g_tests_run++;

    ModelConfig cfg;
    cfg.dim = 64;
    cfg.hidden_dim = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 128;
    cfg.max_seq_len = 256;
    cfg.kv_block_size = 16;

    auto model = LlamaModel::create_synthetic(cfg, 10301, BackendType::AVX2_FP32, false);
    Sampler greedy_sampler(SamplerConfig{0.0f, 0, 1.0f, 42});

    // 1. Chunked Prefill + APC Greedy parity vs serial execution
    std::vector<int32_t> sys_prefix;
    for (int i = 0; i < 36; ++i) sys_prefix.push_back(2 + (i % 25));

    std::vector<std::vector<int32_t>> prompts;
    prompts.push_back({1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23});
    {
        auto p = sys_prefix;
        p.insert(p.end(), {40, 41, 42, 43, 44, 45});
        prompts.push_back(std::move(p));
    }
    {
        auto p = sys_prefix;
        p.insert(p.end(), {50, 51, 52, 53});
        prompts.push_back(std::move(p));
    }
    std::vector<int32_t> long_p;
    for (int i = 0; i < 120; ++i) long_p.push_back(3 + ((i * 7) % 100));
    prompts.push_back(std::move(long_p));
    prompts.push_back(sys_prefix);

    std::vector<std::vector<int32_t>> serial_outputs(prompts.size());
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        PagedKVCacheManager kv_s(cfg, 32);
        kv_s.allocate_sequence(1);
        std::vector<float> logits(cfg.vocab_size);
        CHECK_TRUE(model->forward_prefill(1, prompts[i], 0, kv_s, logits.data()), "serial prefill failed");
        int32_t tok = greedy_sampler.sample(logits.data(), cfg.vocab_size);
        serial_outputs[i].push_back(tok);
        const int32_t max_new = 12;
        for (int s = 1; s < max_new; ++s) {
            const int32_t pos = static_cast<int32_t>(prompts[i].size()) + s - 1;
            CHECK_TRUE(model->forward_token(1, tok, pos, kv_s, logits.data()), "serial decode failed");
            tok = greedy_sampler.sample(logits.data(), cfg.vocab_size);
            serial_outputs[i].push_back(tok);
        }
        kv_s.free_sequence(1);
    }

    {
        PagedKVCacheManager kv(cfg, 48);
        kv.set_prefix_caching(true);
        ContinuousBatchScheduler sched(4, 24);
        std::vector<InferenceRequest> reqs;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            InferenceRequest r;
            r.req_id = static_cast<int32_t>(i + 1);
            r.prompt_tokens = prompts[i];
            r.max_new_tokens = 12;
            reqs.push_back(std::move(r));
        }
        const BatchRunMetrics m = sched.run_all(std::move(reqs), *model, kv, greedy_sampler);
        CHECK_TRUE(m.completed_requests == static_cast<int32_t>(prompts.size()), "chunked prefill missing completions");
        CHECK_TRUE(m.failed_requests == 0, "unexpected failures in chunked prefill");
        CHECK_TRUE(kv.used_blocks() == 0, "chunked prefill leaked active blocks");
        CHECK_TRUE(kv.apc_hits() > 0, "expected APC hits across shared sys_prefix requests");
        for (const auto& r : sched.finished_requests()) {
            const std::size_t idx = static_cast<std::size_t>(r.req_id - 1);
            CHECK_TRUE(r.generated_tokens == serial_outputs[idx],
                       "chunked prefill + APC output diverged from serial greedy");
        }
    }

    // 2. Oversized request fast-rejection (no 100k step hang / exception)
    {
        PagedKVCacheManager kv_tiny(cfg, 2); // max 32 tokens
        ContinuousBatchScheduler sched(2, 16);
        InferenceRequest bad;
        bad.req_id = 10;
        bad.prompt_tokens.assign(50, 5); // needs 4 blocks > 2 total
        bad.max_new_tokens = 4;
        const BatchRunMetrics m = sched.run_all({bad}, *model, kv_tiny, greedy_sampler);
        CHECK_TRUE(m.failed_requests == 1 && m.completed_requests == 0 && m.total_steps <= 2,
                   "oversized request must be fast-rejected");
    }

    // 3. Per-request sampling isolation (Greedy + two distinct seeded samplers in same batch) + multi-EOS
    {
        auto solo_sample = [&](const std::vector<int32_t>& pt, const SamplerConfig& sc, int32_t max_new) {
            PagedKVCacheManager kv_one(cfg, 32);
            ContinuousBatchScheduler s_one(1, 0);
            InferenceRequest r;
            r.req_id = 1;
            r.prompt_tokens = pt;
            r.max_new_tokens = max_new;
            r.has_sampler_config = true;
            r.sampler_config = sc;
            s_one.run_all({r}, *model, kv_one, greedy_sampler);
            return s_one.finished_requests()[0].generated_tokens;
        };

        const std::vector<int32_t> p1 = {4, 8, 12, 16, 20};
        const std::vector<int32_t> p2 = {6, 10, 14, 18, 22, 26};
        const std::vector<int32_t> p3 = {3, 7, 11, 15, 19, 23, 27};
        const SamplerConfig sc_g{0.0f, 0, 1.0f, 1};
        const SamplerConfig sc_1{0.8f, 16, 0.9f, 1001};
        const SamplerConfig sc_2{0.8f, 16, 0.9f, 2002};

        const auto exp1 = solo_sample(p1, sc_g, 14);
        const auto exp2 = solo_sample(p2, sc_1, 14);
        const auto exp3 = solo_sample(p3, sc_2, 14);

        PagedKVCacheManager kv_mix(cfg, 32);
        ContinuousBatchScheduler sched_mix(4, 0);
        InferenceRequest r1{1, p1, 14, -1, true, sc_g, {}, {}, -1, -1, 0, 0, 0, false, false, false, std::mt19937{1}, 0};
        InferenceRequest r2{2, p2, 14, -1, true, sc_1, {}, {}, -1, -1, 0, 0, 0, false, false, false, std::mt19937{1}, 0};
        InferenceRequest r3{3, p3, 14, -1, true, sc_2, {}, {}, -1, -1, 0, 0, 0, false, false, false, std::mt19937{1}, 0};
        const int32_t stop_tok = exp1[2];
        std::size_t expected_stop_len = exp1.size();
        for (std::size_t i = 0; i < exp1.size(); ++i) {
            if (exp1[i] == stop_tok) {
                expected_stop_len = i + 1;
                break;
            }
        }
        InferenceRequest r4;
        r4.req_id = 4;
        r4.prompt_tokens = p1;
        r4.max_new_tokens = 14;
        r4.stop_token_ids = {stop_tok}; // stops at first occurrence of stop_tok

        sched_mix.run_all({r1, r2, r3, r4}, *model, kv_mix, greedy_sampler);
        for (const auto& r : sched_mix.finished_requests()) {
            if (r.req_id == 1) CHECK_TRUE(r.generated_tokens == exp1, "per-request greedy diverged");
            if (r.req_id == 2) CHECK_TRUE(r.generated_tokens == exp2, "per-request sampler 1001 RNG contaminated");
            if (r.req_id == 3) CHECK_TRUE(r.generated_tokens == exp3, "per-request sampler 2002 RNG contaminated");
            if (r.req_id == 4) CHECK_TRUE(r.generated_tokens.size() == expected_stop_len &&
                                          r.generated_tokens.back() == stop_tok &&
                                          r.generated_tokens.size() < exp1.size(),
                                          "multi-EOS stop_token_ids did not stop");
        }
    }

    // 4. Verify long prompt chunking interleaves across multiple steps while decode keeps advancing
    {
        PagedKVCacheManager kv_il(cfg, 64);
        ContinuousBatchScheduler sched_il(4, 32);
        InferenceRequest d1, d2;
        d1.req_id = 1; d1.prompt_tokens = {1, 2, 3, 4, 5, 6}; d1.max_new_tokens = 20;
        d2.req_id = 2; d2.prompt_tokens = {2, 3, 4, 5, 6, 7}; d2.max_new_tokens = 20;
        sched_il.submit(std::move(d1));
        sched_il.submit(std::move(d2));
        sched_il.step(*model, kv_il, greedy_sampler);
        CHECK_TRUE(sched_il.running_count() == 2, "decode requests should be running");

        InferenceRequest long_r;
        long_r.req_id = 3;
        long_r.prompt_tokens.resize(160);
        for (int i = 0; i < 160; ++i) long_r.prompt_tokens[i] = 1 + (i % 80);
        long_r.max_new_tokens = 5;
        sched_il.submit(std::move(long_r));

        int32_t prefill_steps = 0;
        while (sched_il.has_pending()) {
            sched_il.step(*model, kv_il, greedy_sampler);
            if (sched_il.prefilling_count() > 0) prefill_steps++;
        }
        CHECK_TRUE(prefill_steps >= 4, "160-token prompt with chunk=32 must span >= 4 prefill steps");
    }

    // 5. Bug D1 regression: 4-block pool + 2-block pinned prefix + chunk=16 + 3-block non-matching request -> fast reject, no deadlock!
    {
        PagedKVCacheManager kv_d1(cfg, 4);
        ContinuousBatchScheduler sched_d1(2, 16);
        std::vector<int32_t> pinned(32, 7); // 2 full blocks
        CHECK_TRUE(sched_d1.register_shared_prefix(pinned, *model, kv_d1, -1), "register_shared_prefix failed");
        InferenceRequest non_match;
        non_match.req_id = 42;
        non_match.prompt_tokens.assign(48, 9); // 3 blocks > (4 - 2) usable blocks
        non_match.max_new_tokens = 4;
        const BatchRunMetrics m = sched_d1.run_all({non_match}, *model, kv_d1, greedy_sampler);
        CHECK_TRUE(m.failed_requests == 1 && m.completed_requests == 0 && m.total_steps <= 2,
                   "Bug D1: pinned-prefix oversized chunked request must fast-reject without deadlock");
        sched_d1.clear_shared_prefix(kv_d1);
        CHECK_TRUE(kv_d1.used_blocks() == 0, "Bug D1 cleanup leaked blocks");
    }

    // 6. Bug D1 regression: tight 6-block pool + chunk=16 + 4 concurrent requests -> zero Hold-and-Wait deadlock + exact greedy parity
    {
        std::vector<InferenceRequest> tight_reqs;
        std::vector<std::vector<int32_t>> tight_ref(4);
        for (int i = 0; i < 4; ++i) {
            InferenceRequest r;
            r.req_id = i + 1;
            r.prompt_tokens.resize(36 + i * 4);
            for (std::size_t j = 0; j < r.prompt_tokens.size(); ++j) {
                r.prompt_tokens[j] = 1 + static_cast<int32_t>((j * 5 + i * 11) % 90);
            }
            r.max_new_tokens = 6;
            tight_reqs.push_back(r);

            PagedKVCacheManager kv_r(cfg, 16);
            kv_r.allocate_sequence(1);
            std::vector<float> logits(cfg.vocab_size);
            CHECK_TRUE(model->forward_prefill(1, r.prompt_tokens, 0, kv_r, logits.data()), "tight ref prefill failed");
            int32_t t = greedy_sampler.sample(logits.data(), cfg.vocab_size);
            tight_ref[i].push_back(t);
            for (int s = 1; s < r.max_new_tokens; ++s) {
                CHECK_TRUE(model->forward_token(1, t, static_cast<int32_t>(r.prompt_tokens.size()) + s - 1, kv_r, logits.data()), "tight ref decode failed");
                t = greedy_sampler.sample(logits.data(), cfg.vocab_size);
                tight_ref[i].push_back(t);
            }
            kv_r.free_sequence(1);
        }

        PagedKVCacheManager kv_tight(cfg, 6);
        ContinuousBatchScheduler sched_tight(4, 16);
        const BatchRunMetrics mt = sched_tight.run_all(tight_reqs, *model, kv_tight, greedy_sampler);
        CHECK_TRUE(mt.completed_requests == 4 && mt.failed_requests == 0, "tight chunked pool failed to complete all 4 reqs");
        CHECK_TRUE(kv_tight.used_blocks() == 0, "tight chunked pool leaked blocks");
        for (const auto& r : sched_tight.finished_requests()) {
            CHECK_TRUE(r.generated_tokens == tight_ref[static_cast<std::size_t>(r.req_id - 1)],
                       "tight chunked pool output diverged from serial greedy");
        }
    }

    std::cout << "  [PASS] test_scheduler_chunked_prefill_and_per_request_sampling\n";
}

void test_batch_scheduler_zero_heap_alloc() {
    g_tests_run++;

    ModelConfig cfg;
    cfg.dim = 128;
    cfg.hidden_dim = 256;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.vocab_size = 256;
    cfg.max_seq_len = 256;
    cfg.kv_block_size = 16;

    auto model = LlamaModel::create_synthetic(cfg, 10401, BackendType::AVX2_FP32, true);

    const std::vector<std::pair<BackendType, KVDType>> modes = {
        {BackendType::AVX2_FP32, KVDType::FP32},
        {BackendType::AVX2_INT8, KVDType::FP16},
    };

    for (const auto& mode : modes) {
        model->set_backend(mode.first);
        ModelConfig kv_cfg = cfg;
        kv_cfg.kv_dtype = mode.second;
        PagedKVCacheManager kv(kv_cfg, 64);
        kv.set_prefix_caching(true);

        ContinuousBatchScheduler sched(4, 0);
        Sampler sampler(SamplerConfig{0.0f, 32, 0.9f, 42}, cfg.vocab_size);
        sampler.reserve_workspace(cfg.vocab_size);

        for (int b = 0; b < 4; ++b) {
            InferenceRequest r;
            r.req_id = b + 1;
            r.prompt_tokens = {1 + b, 5 + b, 9 + b, 13 + b, 17 + b, 21 + b, 25 + b, 29 + b};
            r.max_new_tokens = 48;
            r.has_sampler_config = true;
            r.sampler_config = (b % 2 == 0)
                ? SamplerConfig{0.0f, 0, 1.0f, static_cast<uint32_t>(100 + b)}
                : SamplerConfig{0.8f, 32, 0.9f, static_cast<uint32_t>(200 + b)};
            sched.submit(std::move(r));
        }

        // Warm up: admit all 4 into running_ and run 1 batched decode step to initialize ThreadPool/logits_buf_
        sched.step(*model, kv, sampler);
        sched.step(*model, kv, sampler);
        CHECK_TRUE(sched.running_count() == 4 && sched.waiting_count() == 0 && sched.prefilling_count() == 0,
                   "all 4 requests must be in steady-state running_");

        g_heap_alloc_count.store(0, std::memory_order_release);
        g_track_allocs.store(true, std::memory_order_release);
        for (int step = 0; step < 32; ++step) {
            sched.step(*model, kv, sampler);
        }
        g_track_allocs.store(false, std::memory_order_release);
        const std::size_t allocs = g_heap_alloc_count.load(std::memory_order_acquire);
        CHECK_TRUE(allocs == 0,
                   std::string("batch scheduler non-zero heap allocs (")
                   + backend_name(mode.first) + ", " + kv_dtype_name(mode.second)
                   + "): " + std::to_string(allocs));

        while (sched.has_pending()) {
            sched.step(*model, kv, sampler);
        }
        CHECK_TRUE(kv.used_blocks() == 0, "batch zero-alloc test leaked active blocks");
    }

    std::cout << "  [PASS] test_batch_scheduler_zero_heap_alloc (32 steps x B=4 x 2 modes = 0 heap allocs)\n";
}

void test_spin_thread_pool_zero_alloc() {
    g_tests_run++;

    ThreadPool pool(4);
    constexpr int32_t kN = 1024;
    std::vector<int32_t> hits(kN, 0);

    // Warmup once
    pool.parallel_for_1d(0, kN, 16, [&](int32_t b, int32_t e, int32_t) {
        for (int32_t i = b; i < e; ++i) hits[i] = i;
    });

    g_heap_alloc_count.store(0, std::memory_order_release);
    g_track_allocs.store(true, std::memory_order_release);
    for (int32_t iter = 0; iter < 200; ++iter) {
        pool.parallel_for_1d(0, kN, 16, [&](int32_t b, int32_t e, int32_t) {
            for (int32_t i = b; i < e; ++i) {
                hits[i] += 1;
            }
        });
    }
    // Nested call must execute inline without deadlock or heap allocation across all threads
    std::atomic<int32_t> nested_sum{0};
    pool.parallel_for_1d(0, 64, 8, [&](int32_t b, int32_t e, int32_t) {
        pool.parallel_for_1d(b, e, 2, [&](int32_t nb, int32_t ne, int32_t) {
            for (int32_t i = nb; i < ne; ++i) {
                nested_sum.fetch_add(1, std::memory_order_relaxed);
            }
        });
    });
    g_track_allocs.store(false, std::memory_order_release);
    const std::size_t allocs = g_heap_alloc_count.load(std::memory_order_acquire);

    CHECK_TRUE(allocs == 0, "ThreadPool dispatch allocated on heap: " + std::to_string(allocs));
    for (int32_t i = 0; i < kN; ++i) {
        if (hits[i] != i + 200) {
            CHECK_TRUE(false, "ThreadPool element mismatch at index " + std::to_string(i));
            break;
        }
    }
    CHECK_TRUE(nested_sum.load(std::memory_order_relaxed) == 64, "ThreadPool nested inline execution count mismatch");

    std::cout << "  [PASS] test_spin_thread_pool_zero_alloc (200 dispatches x 4 threads = 0 heap allocs)\n";
}

void test_avx_vnni_runtime_dispatch_parity() {
    g_tests_run++;

    const bool has_vnni = cpu_supports_avx_vnni();
    const bool prev_en = is_avx_vnni_enabled();

    // 1. Exact integer group dot product parity across random signed values in [-127, 127]
    std::mt19937 rng(11002);
    std::uniform_int_distribution<int> idist(-127, 127);
    for (int trial = 0; trial < 200; ++trial) {
        alignas(32) int8_t w[32], x[32];
        int32_t xsum = 0, ref = 0;
        for (int i = 0; i < 32; ++i) {
            w[i] = static_cast<int8_t>(idist(rng));
            x[i] = static_cast<int8_t>(idist(rng));
            xsum += static_cast<int32_t>(x[i]);
            ref  += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
        }
        const int32_t d_avx2 = q8_group_dot_avx2(w, x);
        const int32_t d_vnni = q8_group_dot_vnni(w, static_cast<int16_t>(xsum), x);
        CHECK_TRUE(d_avx2 == ref, "q8_group_dot_avx2 != exact int32 reference");
        CHECK_TRUE(d_vnni == ref, "q8_group_dot_vnni != exact int32 reference");
    }

    // 2. Compare Q8_0 and Q4_0 GEMV/GEMM/fused QKV/SwiGLU with VNNI off vs on
    const int32_t M = 6, K = 160, N = 128, KV = 64, H = 192;
    auto A  = random_vec(static_cast<std::size_t>(M) * K, 11010, 0.5f);
    auto Wq = random_vec(static_cast<std::size_t>(N) * K, 11011, 0.2f);
    auto Wk = random_vec(static_cast<std::size_t>(KV) * K, 11012, 0.2f);
    auto Wv = random_vec(static_cast<std::size_t>(KV) * K, 11013, 0.2f);
    auto Wg = random_vec(static_cast<std::size_t>(H) * K, 11014, 0.2f);
    auto Wu = random_vec(static_cast<std::size_t>(H) * K, 11015, 0.2f);

    auto q8_q = quantize_fp32_to_q8_0(Wq.data(), N, K);
    auto q8_k = quantize_fp32_to_q8_0(Wk.data(), KV, K);
    auto q8_v = quantize_fp32_to_q8_0(Wv.data(), KV, K);
    auto q8_g = quantize_fp32_to_q8_0(Wg.data(), H, K);
    auto q8_u = quantize_fp32_to_q8_0(Wu.data(), H, K);

    auto q4_q = quantize_fp32_to_q4_0(Wq.data(), N, K);
    auto q4_k = quantize_fp32_to_q4_0(Wk.data(), KV, K);
    auto q4_v = quantize_fp32_to_q4_0(Wv.data(), KV, K);
    auto q4_g = quantize_fp32_to_q4_0(Wg.data(), H, K);
    auto q4_u = quantize_fp32_to_q4_0(Wu.data(), H, K);

    std::vector<float> y8_a(N), y8_v(N), q8a(N), k8a(KV), v8a(KV), q8v(N), k8v(KV), v8v(KV);
    std::vector<float> h8_a(H), h8_v(H), c8_a(static_cast<std::size_t>(M) * N), c8_v(static_cast<std::size_t>(M) * N);
    std::vector<float> y4_a(N), y4_v(N), h4_a(H), h4_v(H), c4_a(static_cast<std::size_t>(M) * N), c4_v(static_cast<std::size_t>(M) * N);

    set_avx_vnni_enabled(false);
    gemv_q8_0_avx2(y8_a.data(), q8_q, A.data());
    gemv_q8_0_qkv_avx2(q8a.data(), k8a.data(), v8a.data(), q8_q, q8_k, q8_v, nullptr, nullptr, nullptr, A.data());
    gemv_q8_0_gate_up_swiglu_avx2(h8_a.data(), q8_g, q8_u, A.data());
    gemm_q8_0_avx2(c8_a.data(), A.data(), q8_q, M);
    gemv_q4_0_avx2(y4_a.data(), q4_q, A.data());
    gemv_q4_0_gate_up_swiglu_avx2(h4_a.data(), q4_g, q4_u, A.data());
    gemm_q4_0_avx2(c4_a.data(), A.data(), q4_q, M);

    set_avx_vnni_enabled(true);
    gemv_q8_0_avx2(y8_v.data(), q8_q, A.data());
    gemv_q8_0_qkv_avx2(q8v.data(), k8v.data(), v8v.data(), q8_q, q8_k, q8_v, nullptr, nullptr, nullptr, A.data());
    gemv_q8_0_gate_up_swiglu_avx2(h8_v.data(), q8_g, q8_u, A.data());
    gemm_q8_0_avx2(c8_v.data(), A.data(), q8_q, M);
    gemv_q4_0_avx2(y4_v.data(), q4_q, A.data());
    gemv_q4_0_gate_up_swiglu_avx2(h4_v.data(), q4_g, q4_u, A.data());
    gemm_q4_0_avx2(c4_v.data(), A.data(), q4_q, M);

    set_avx_vnni_enabled(prev_en);

    CHECK_TRUE(max_abs_diff(y8_a.data(), y8_v.data(), N) < 1e-4, "Q8 GEMV VNNI != AVX2");
    CHECK_TRUE(max_abs_diff(q8a.data(), q8v.data(), N) < 1e-4 && max_abs_diff(k8a.data(), k8v.data(), KV) < 1e-4,
               "Q8 fused QKV VNNI != AVX2");
    CHECK_TRUE(max_abs_diff(h8_a.data(), h8_v.data(), H) < 1e-4, "Q8 fused SwiGLU VNNI != AVX2");
    CHECK_TRUE(max_abs_diff(c8_a.data(), c8_v.data(), M * N) < 1e-4, "Q8 GEMM VNNI != AVX2");
    CHECK_TRUE(max_abs_diff(y4_a.data(), y4_v.data(), N) < 1e-4, "Q4 GEMV VNNI != AVX2");
    CHECK_TRUE(max_abs_diff(h4_a.data(), h4_v.data(), H) < 1e-4, "Q4 fused SwiGLU VNNI != AVX2");
    CHECK_TRUE(max_abs_diff(c4_a.data(), c4_v.data(), M * N) < 1e-4, "Q4 GEMM VNNI != AVX2");

    std::cout << "  [PASS] test_avx_vnni_runtime_dispatch_parity (hw_vnni=" << (has_vnni ? "YES" : "NO") << ")\n";
}

void test_q4_0_quantization_and_minf_v2() {
    g_tests_run++;

    // 1. Verify Q4_0 compression ratio (~7.11x), cosine similarity, and naive == AVX2/VNNI
    const int32_t out_d = 128, in_d = 256;
    auto W = random_vec(static_cast<std::size_t>(out_d) * in_d, 11101, 0.2f);
    auto x = random_vec(in_d, 11102, 0.5f);
    QuantStats st{};
    QuantizedMatrixQ4 q4 = quantize_fp32_to_q4_0(W.data(), out_d, in_d, &st);
    CHECK_TRUE(st.compression_ratio > 7.0 && st.compression_ratio < 7.2, "Q4_0 compression ratio unexpected");
    CHECK_TRUE(st.cosine_sim > 0.985, "Q4_0 cosine similarity < 0.985");

    std::vector<float> yn(out_d), ya(out_d);
    gemv_q4_0_naive(yn.data(), q4, x.data());
    gemv_q4_0_avx2(ya.data(), q4, x.data());
    CHECK_TRUE(max_abs_diff(yn.data(), ya.data(), out_d) < 1e-4, "Q4_0 GEMV AVX2 != naive");

    // 2. Round-trip offline Q4_0 .minf v2 (Q8_0 embed_tokens + Q4_0 Transformer layers) + inspect CRC32
    const std::filesystem::path tmp_path = std::filesystem::temp_directory_path() / "mini_infer_test_q4_v2.minf";
    const int32_t dim = 64, hidden = 128, n_layers = 2, n_heads = 4, n_kv_heads = 2, vocab = 64, max_seq = 128;
    const int32_t kv_dim = n_kv_heads * (dim / n_heads);
    auto align64 = [](uint64_t v) -> uint64_t { return (v + 63ull) & ~63ull; };

    struct EntryBuild { std::string name; MinfDType dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };
    std::vector<EntryBuild> items;
    auto add_fp32 = [&](const std::string& name, std::vector<int64_t> shape, uint32_t seed, bool ones = false) {
        std::size_t n = 1;
        for (auto d : shape) n *= static_cast<std::size_t>(d);
        std::vector<float> v = ones ? std::vector<float>(n, 1.0f) : random_vec(n, seed, 0.08f);
        std::vector<uint8_t> raw(n * sizeof(float));
        std::memcpy(raw.data(), v.data(), raw.size());
        items.push_back({name, MinfDType::FP32, std::move(shape), std::move(raw)});
    };
    auto add_q8 = [&](const std::string& name, int32_t o, int32_t in, uint32_t seed) {
        auto fp = random_vec(static_cast<std::size_t>(o) * in, seed, 0.08f);
        QuantizedMatrixQ8 qm = quantize_fp32_to_q8_0(fp.data(), o, in);
        const std::size_t qs_b = static_cast<std::size_t>(o) * qm.padded_in_dim;
        const std::size_t sc_off = align64(qs_b);
        const std::size_t sc_b = static_cast<std::size_t>(o) * qm.groups_per_row * sizeof(float);
        std::vector<uint8_t> raw(sc_off + sc_b, 0);
        std::memcpy(raw.data(), qm.qs.get(), qs_b);
        std::memcpy(raw.data() + sc_off, qm.scales.get(), sc_b);
        items.push_back({name, MinfDType::Q8_0, {o, in}, std::move(raw)});
    };
    auto add_q4 = [&](const std::string& name, int32_t o, int32_t in, uint32_t seed) {
        auto fp = random_vec(static_cast<std::size_t>(o) * in, seed, 0.08f);
        QuantizedMatrixQ4 qm = quantize_fp32_to_q4_0(fp.data(), o, in);
        const std::size_t qs_b = static_cast<std::size_t>(o) * qm.row_qs_bytes();
        const std::size_t sc_off = align64(qs_b);
        const std::size_t sc_b = static_cast<std::size_t>(o) * qm.groups_per_row * sizeof(uint16_t);
        std::vector<uint8_t> raw(sc_off + sc_b, 0);
        std::memcpy(raw.data(), qm.qs.get(), qs_b);
        std::memcpy(raw.data() + sc_off, qm.scales.get(), sc_b);
        items.push_back({name, MinfDType::Q4_0, {o, in}, std::move(raw)});
    };

    add_q8("model.embed_tokens.weight", vocab, dim, 4001);
    for (int32_t l = 0; l < n_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        add_fp32(p + ".input_layernorm.weight", {dim}, 4010 + l * 20, true);
        add_q4(p + ".self_attn.q_proj.weight", dim, dim, 4011 + l * 20);
        add_q4(p + ".self_attn.k_proj.weight", kv_dim, dim, 4012 + l * 20);
        add_q4(p + ".self_attn.v_proj.weight", kv_dim, dim, 4013 + l * 20);
        add_q4(p + ".self_attn.o_proj.weight", dim, dim, 4014 + l * 20);
        add_fp32(p + ".post_attention_layernorm.weight", {dim}, 4015 + l * 20, true);
        add_q4(p + ".mlp.gate_proj.weight", hidden, dim, 4016 + l * 20);
        add_q4(p + ".mlp.up_proj.weight", hidden, dim, 4017 + l * 20);
        add_q4(p + ".mlp.down_proj.weight", dim, hidden, 4018 + l * 20);
    }
    add_fp32("model.norm.weight", {dim}, 4099, true);

    uint64_t off = align64(sizeof(MinfHeader) + items.size() * sizeof(MinfTensorEntry));
    std::vector<MinfTensorEntry> entries(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        MinfTensorEntry e{};
        std::strncpy(e.name, items[i].name.c_str(), sizeof(e.name) - 1);
        e.dtype = static_cast<uint32_t>(items[i].dtype);
        e.ndim = static_cast<uint32_t>(items[i].shape.size());
        for (std::size_t d = 0; d < items[i].shape.size(); ++d) e.shape[d] = items[i].shape[d];
        e.offset = off;
        e.nbytes = items[i].bytes.size();
        e.crc32 = compute_crc32(items[i].bytes.data(), items[i].bytes.size());
        entries[i] = e;
        off = align64(off + e.nbytes);
    }
    MinfHeader hdr{};
    hdr.magic = kMinfMagic; hdr.version = kMinfVersionV2;
    hdr.dim = dim; hdr.hidden_dim = hidden; hdr.n_layers = n_layers;
    hdr.n_heads = n_heads; hdr.n_kv_heads = n_kv_heads; hdr.vocab_size = vocab;
    hdr.max_seq_len = max_seq; hdr.rms_norm_eps = 1e-6f; hdr.rope_theta = 1000000.0f;
    hdr.quant_mode = static_cast<uint32_t>(QuantType::Q4_0);
    hdr.tie_word_embeddings = 1;
    hdr.tensor_count = static_cast<uint32_t>(items.size());
    {
        std::ofstream out(tmp_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(entries.data()), entries.size() * sizeof(MinfTensorEntry));
        for (std::size_t i = 0; i < items.size(); ++i) {
            const uint64_t pos = static_cast<uint64_t>(out.tellp());
            if (entries[i].offset > pos) {
                std::vector<char> zeros(static_cast<std::size_t>(entries[i].offset - pos), 0);
                out.write(zeros.data(), zeros.size());
            }
            out.write(reinterpret_cast<const char*>(items[i].bytes.data()), static_cast<std::streamsize>(items[i].bytes.size()));
        }
    }

    CHECK_TRUE(LlamaModel::inspect_minf_v2(tmp_path.string()).all_valid, "Q4_0 .minf v2 inspect CRC32 failed");
    {
        auto model = LlamaModel::load_from_minf(tmp_path.string(), BackendType::AVX2_Q4, false);
        CHECK_TRUE(model->is_q4_only(), "expected q4_only_ == true");

        ModelConfig kv_cfg = model->config();
        kv_cfg.kv_dtype = KVDType::FP16;
        PagedKVCacheManager kv1(kv_cfg, 16), kv2(kv_cfg, 16);
        kv1.allocate_sequence(0); kv2.allocate_sequence(0);
        std::vector<int32_t> prompt = {1, 4, 7, 10, 13};
        std::vector<float> lp(vocab), ls(vocab);
        CHECK_TRUE(model->forward_prefill(0, prompt, 0, kv1, lp.data()), "Q4_0 prefill failed");
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            CHECK_TRUE(model->forward_token(0, prompt[i], static_cast<int32_t>(i), kv2, ls.data()), "Q4_0 token failed");
        }
        CHECK_TRUE(max_abs_diff(lp.data(), ls.data(), vocab) < 1e-4, "Q4_0 prefill != token decode");

        // Zero-alloc 64-step single decode under Q4_0 + FP16 KV + ThreadPool
        Sampler samp(SamplerConfig{0.8f, 16, 0.9f, 77}, vocab);
        int32_t tok = samp.sample(ls.data(), vocab);
        g_heap_alloc_count.store(0, std::memory_order_release);
        g_track_allocs.store(true, std::memory_order_release);
        for (int s = 0; s < 64; ++s) {
            model->forward_token(0, tok, static_cast<int32_t>(prompt.size()) + s, kv2, ls.data());
            tok = samp.sample(ls.data(), vocab);
        }
        g_track_allocs.store(false, std::memory_order_release);
        CHECK_TRUE(g_heap_alloc_count.load() == 0, "Q4_0 single decode had non-zero heap allocs");
        kv1.free_sequence(0); kv2.free_sequence(0);

        // Zero-alloc 32-step B=4 batch decode under Q4_0 + FP16 KV + ThreadPool
        PagedKVCacheManager kvb(kv_cfg, 64);
        kvb.set_prefix_caching(true);
        ContinuousBatchScheduler sched(4, 0);
        samp.reserve_workspace(vocab);
        for (int b = 0; b < 4; ++b) {
            InferenceRequest r;
            r.req_id = b + 1;
            r.prompt_tokens = {1 + b, 3 + b, 5 + b, 7 + b};
            r.max_new_tokens = 40;
            r.has_sampler_config = true;
            r.sampler_config = (b % 2 == 0) ? SamplerConfig{0.0f, 0, 1.0f, 1} : SamplerConfig{0.8f, 16, 0.9f, static_cast<uint32_t>(50 + b)};
            sched.submit(std::move(r));
        }
        sched.step(*model, kvb, samp);
        sched.step(*model, kvb, samp);
        g_heap_alloc_count.store(0, std::memory_order_release);
        g_track_allocs.store(true, std::memory_order_release);
        for (int s = 0; s < 32; ++s) sched.step(*model, kvb, samp);
        g_track_allocs.store(false, std::memory_order_release);
        CHECK_TRUE(g_heap_alloc_count.load() == 0, "Q4_0 batch decode had non-zero heap allocs");
        while (sched.has_pending()) sched.step(*model, kvb, samp);
    }
    std::filesystem::remove(tmp_path);
    std::cout << "  [PASS] test_q4_0_quantization_and_minf_v2\n";
}

} // namespace

int main() {
    std::cout << "Running mini-infer test suite...\n";
    test_operators_aligned_and_irregular();
    test_quantization_q8_0();
    test_paged_kv_cache_and_cow();
    test_scheduler_and_preemption();
    test_end_to_end_python_golden();
    test_minf_v2_and_qkv_bias();
    test_chunked_prefill_and_arena_scope();
    test_streaming_utf8_decoder();
    test_zero_heap_alloc_decode();
    test_offline_q8_minf_v2();
    test_paged_kv_telemetry_conservation();
    test_batched_decode_and_scheduler_parity();
    test_llama3_rope_and_tokenizer_profile();
    test_online_softmax_and_fp16_kv_cache();
    test_auto_block_hash_prefix_cache_lru();
    test_scheduler_chunked_prefill_and_per_request_sampling();
    test_batch_scheduler_zero_heap_alloc();
    test_spin_thread_pool_zero_alloc();
    test_avx_vnni_runtime_dispatch_parity();
    test_q4_0_quantization_and_minf_v2();

    std::cout << "\nSummary: " << (g_tests_run - g_tests_failed) << "/" << g_tests_run << " test suites passed.\n";
    return (g_tests_failed == 0) ? 0 : 1;
}
