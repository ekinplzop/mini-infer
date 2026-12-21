#include "mini_infer/kernels.h"
#include "mini_infer/llama_model.h"
#include "mini_infer/paged_kv_cache.h"
#include "mini_infer/sampler.h"
#include "mini_infer/scheduler.h"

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

            // Warmup 1 decode token so OpenMP thread pool is initialized before tracking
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

    std::cout << "\nSummary: " << (g_tests_run - g_tests_failed) << "/" << g_tests_run << " test suites passed.\n";
    return (g_tests_failed == 0) ? 0 : 1;
}
