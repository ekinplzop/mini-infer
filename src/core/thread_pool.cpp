#include "mini_infer/thread_pool.h"

#include <algorithm>
#include <cstdlib>
#include <omp.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
inline void cpu_pause() noexcept { _mm_pause(); }
#else
inline void cpu_pause() noexcept {}
#endif

namespace mini_infer {

namespace {

thread_local bool g_in_parallel = false;

int32_t detect_default_threads() noexcept {
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        const int parsed = std::atoi(env);
        if (parsed > 0) {
            return parsed;
        }
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return (hw > 0) ? static_cast<int32_t>(hw) : 1;
}

} // namespace

ThreadPool::ThreadPool(int32_t num_threads) {
    const int32_t n = (num_threads > 0) ? num_threads : detect_default_threads();
    std::lock_guard<std::mutex> lk(dispatch_mutex_);
    spawn_workers_locked(std::max<int32_t>(1, n));
}

ThreadPool::~ThreadPool() {
    std::lock_guard<std::mutex> lk(dispatch_mutex_);
    stop_workers_locked();
}

ThreadPool& ThreadPool::global() {
    static ThreadPool instance(0);
    return instance;
}

void ThreadPool::spawn_workers_locked(int32_t total_threads) {
    active_threads_.store(total_threads, std::memory_order_release);
    stop_.store(false, std::memory_order_release);
    const uint64_t start_gen = generation_.load(std::memory_order_acquire);
    const int32_t num_workers = total_threads - 1;
    workers_.reserve(static_cast<std::size_t>(std::max<int32_t>(0, num_workers)));
    for (int32_t i = 0; i < num_workers; ++i) {
        workers_.emplace_back(&ThreadPool::worker_loop, this, i + 1, start_gen);
    }
}

void ThreadPool::stop_workers_locked() {
    if (workers_.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> wlk(wake_mutex_);
        stop_.store(true, std::memory_order_seq_cst);
        generation_.fetch_add(1, std::memory_order_seq_cst);
    }
    wake_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();
    sleeping_count_.store(0, std::memory_order_release);
    active_workers_.store(0, std::memory_order_release);
    active_threads_.store(1, std::memory_order_release);
}

void ThreadPool::set_num_threads(int32_t num_threads) {
    const int32_t n = (num_threads > 0) ? num_threads : detect_default_threads();
    std::lock_guard<std::mutex> lk(dispatch_mutex_);
    if (n == active_threads_.load(std::memory_order_acquire)) {
        return;
    }
    stop_workers_locked();
    spawn_workers_locked(std::max<int32_t>(1, n));
}

void ThreadPool::execute_work(int32_t thread_idx) noexcept {
    const int32_t end = end_idx_;
    const int32_t g   = grain_;
    TaskFn fn         = fn_;
    void* ctx         = ctx_;

    const bool prev = g_in_parallel;
    g_in_parallel = true;
    while (true) {
        const int32_t b = next_idx_.fetch_add(g, std::memory_order_relaxed);
        if (b >= end) {
            break;
        }
        const int32_t e = std::min(end, b + g);
        fn(ctx, b, e, thread_idx);
    }
    g_in_parallel = prev;
}

void ThreadPool::worker_loop(int32_t thread_idx, uint64_t start_gen) {
    // Capture start_gen at spawn time (not OS thread start time) so a task dispatched
    // before this thread begins running can never be skipped.
    uint64_t seen_gen = start_gen;

    while (true) {
        // Hybrid short spin window: catches back-to-back layer launches in sub-microsecond latency.
        uint64_t cur_gen = generation_.load(std::memory_order_acquire);
        if (cur_gen == seen_gen) {
            for (int32_t s = 0; s < kSpinIters; ++s) {
                cpu_pause();
                cur_gen = generation_.load(std::memory_order_acquire);
                if (cur_gen != seen_gen) {
                    break;
                }
            }
        }

        if (cur_gen == seen_gen) {
            std::unique_lock<std::mutex> wlk(wake_mutex_);
            sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
            wake_cv_.wait(wlk, [&]() {
                return generation_.load(std::memory_order_seq_cst) != seen_gen ||
                       stop_.load(std::memory_order_seq_cst);
            });
            sleeping_count_.fetch_sub(1, std::memory_order_seq_cst);
            cur_gen = generation_.load(std::memory_order_acquire);
        }

        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        seen_gen = cur_gen;

        execute_work(thread_idx);
        active_workers_.fetch_sub(1, std::memory_order_release);
    }
}

void ThreadPool::parallel_for_1d_raw(
    int32_t begin,
    int32_t end,
    int32_t grain,
    TaskFn fn,
    void* ctx) noexcept {
    if (begin >= end || !fn) {
        return;
    }
    const int32_t eff_grain = std::max<int32_t>(1, grain);
    const int32_t n_threads = active_threads_.load(std::memory_order_relaxed);
    const int32_t total = end - begin;

    if (n_threads <= 1 || g_in_parallel || total <= eff_grain || workers_.empty()) {
        const bool prev = g_in_parallel;
        g_in_parallel = true;
        fn(ctx, begin, end, 0);
        g_in_parallel = prev;
        return;
    }

    const int32_t num_workers = static_cast<int32_t>(workers_.size());
    next_idx_.store(begin, std::memory_order_relaxed);
    end_idx_ = end;
    grain_   = eff_grain;
    fn_      = fn;
    ctx_     = ctx;

    active_workers_.store(num_workers, std::memory_order_release);
    // seq_cst release pairs with worker sleeping_count_ increment to guarantee zero lost wakeups
    generation_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_count_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> wlk(wake_mutex_);
        wake_cv_.notify_all();
    }

    execute_work(0);

    // Wait for all workers to complete this generation (pure spin for minimal barrier latency)
    while (active_workers_.load(std::memory_order_acquire) != 0) {
        cpu_pause();
    }
}

void set_num_threads(int32_t num_threads) {
    ThreadPool::global().set_num_threads(num_threads);
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
}

int32_t get_num_threads() noexcept {
    return ThreadPool::global().num_threads();
}

} // namespace mini_infer
