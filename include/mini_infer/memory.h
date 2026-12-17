#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace mini_infer {

constexpr std::size_t kCacheLineAlign = 64;

void* aligned_alloc_64(std::size_t bytes);
void aligned_free_64(void* ptr) noexcept;

template <typename T>
struct AlignedDeleter {
    void operator()(T* ptr) const noexcept {
        aligned_free_64(static_cast<void*>(ptr));
    }
};

template <typename T>
using AlignedPtr = std::unique_ptr<T[], AlignedDeleter<T>>;

template <typename T>
AlignedPtr<T> make_aligned_array(std::size_t count) {
    if (count == 0) {
        return nullptr;
    }
    void* mem = aligned_alloc_64(count * sizeof(T));
    if (!mem) {
        throw std::bad_alloc();
    }
    return AlignedPtr<T>(static_cast<T*>(mem));
}

/**
 * Pre-allocated scratchpad memory pool for zero-heap-allocation inference loops.
 * Every allocation is aligned to 64 bytes (cache-line / AVX-512 friendly).
 */
class ArenaAllocator {
public:
    explicit ArenaAllocator(std::size_t capacity_bytes);
    ~ArenaAllocator();

    ArenaAllocator(const ArenaAllocator&) = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;
    ArenaAllocator(ArenaAllocator&& other) noexcept;
    ArenaAllocator& operator=(ArenaAllocator&& other) noexcept;

    template <typename T>
    T* alloc_aligned(std::size_t count, std::size_t alignment = kCacheLineAlign) {
        std::size_t bytes = count * sizeof(T);
        void* p = alloc_raw(bytes, alignment);
        return static_cast<T*>(p);
    }

    void* alloc_raw(std::size_t bytes, std::size_t alignment = kCacheLineAlign);
    void reset() noexcept;

    std::size_t mark() const noexcept { return offset_; }
    void restore(std::size_t saved_offset) noexcept {
        if (saved_offset <= offset_) {
            offset_ = saved_offset;
        }
    }

    std::size_t used_bytes() const noexcept { return offset_; }
    std::size_t peak_bytes() const noexcept { return peak_offset_; }
    std::size_t capacity_bytes() const noexcept { return capacity_; }

private:
    uint8_t* base_        = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_   = 0;
    std::size_t peak_offset_ = 0;
};

/**
 * RAII scratchpad guard: restores ArenaAllocator offset on scope exit
 * while preserving `peak_bytes()` high-water mark.
 */
class ArenaScope {
public:
    explicit ArenaScope(ArenaAllocator* arena) noexcept
        : arena_(arena), saved_offset_(arena ? arena->mark() : 0) {}

    ~ArenaScope() {
        if (arena_) {
            arena_->restore(saved_offset_);
        }
    }

    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;

private:
    ArenaAllocator* arena_;
    std::size_t saved_offset_;
};

} // namespace mini_infer
