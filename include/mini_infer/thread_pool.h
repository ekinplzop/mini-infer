#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace mini_infer {

/**
 * Pure C++20 persistent hybrid spin-wait thread pool.
 *
 * - Zero heap allocations on steady-state dispatch (function pointer + void* context, no std::function).
 * - Short atomic spin window (`kSpinIters` x pause) eliminates OS wakeup latency across back-to-back
 *   Transformer layer launches, then backs off to condition_variable sleep (0% idle CPU in --chat).
 * - Re-entrant safe: nested parallel_for_1d calls execute inline on the calling thread.
 */
class ThreadPool {
public:
    using TaskFn = void (*)(void* ctx, int32_t begin, int32_t end, int32_t thread_idx);

    explicit ThreadPool(int32_t num_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    static ThreadPool& global();

    void set_num_threads(int32_t num_threads);
    int32_t num_threads() const noexcept { return active_threads_.load(std::memory_order_relaxed); }

    void parallel_for_1d_raw(int32_t begin, int32_t end, int32_t grain, TaskFn fn, void* ctx) noexcept;

    template <typename Fn>
    void parallel_for_1d(int32_t begin, int32_t end, int32_t grain, Fn&& fn) noexcept {
        using FnType = std::remove_reference_t<Fn>;
        struct Trampoline {
            static void call(void* raw_ctx, int32_t b, int32_t e, int32_t tid) {
                (*static_cast<FnType*>(raw_ctx))(b, e, tid);
            }
        };
        parallel_for_1d_raw(begin, end, grain, &Trampoline::call, static_cast<void*>(&fn));
    }

private:
    void spawn_workers_locked(int32_t total_threads);
    void stop_workers_locked();
    void worker_loop(int32_t thread_idx, uint64_t start_gen);
    void execute_work(int32_t thread_idx) noexcept;

    static constexpr int32_t kSpinIters = 400;

    std::atomic<int32_t>  active_threads_{1};
    std::vector<std::thread> workers_;

    std::atomic<uint64_t> generation_{0};
    std::atomic<bool>     stop_{false};
    std::atomic<int32_t>  active_workers_{0};
    std::atomic<int32_t>  sleeping_count_{0};

    std::atomic<int32_t>  next_idx_{0};
    int32_t               end_idx_ = 0;
    int32_t               grain_   = 1;
    TaskFn                fn_      = nullptr;
    void*                 ctx_     = nullptr;

    std::mutex              dispatch_mutex_;
    std::mutex              wake_mutex_;
    std::condition_variable wake_cv_;
};

void set_num_threads(int32_t num_threads);
int32_t get_num_threads() noexcept;

} // namespace mini_infer
