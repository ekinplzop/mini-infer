#include "mini_infer/memory.h"

#include <cstdlib>
#include <cstring>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace mini_infer {

void* aligned_alloc_64(std::size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
#ifdef _WIN32
    return _aligned_malloc(bytes, kCacheLineAlign);
#else
    std::size_t padded = (bytes + kCacheLineAlign - 1) & ~(kCacheLineAlign - 1);
    return std::aligned_alloc(kCacheLineAlign, padded);
#endif
}

void aligned_free_64(void* ptr) noexcept {
    if (!ptr) {
        return;
    }
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

ArenaAllocator::ArenaAllocator(std::size_t capacity_bytes)
    : capacity_(capacity_bytes) {
    if (capacity_bytes > 0) {
        base_ = static_cast<uint8_t*>(aligned_alloc_64(capacity_bytes));
        if (!base_) {
            throw std::bad_alloc();
        }
        std::memset(base_, 0, capacity_bytes);
    }
}

ArenaAllocator::~ArenaAllocator() {
    aligned_free_64(base_);
    base_ = nullptr;
}

ArenaAllocator::ArenaAllocator(ArenaAllocator&& other) noexcept
    : base_(other.base_),
      capacity_(other.capacity_),
      offset_(other.offset_),
      peak_offset_(other.peak_offset_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
    other.peak_offset_ = 0;
}

ArenaAllocator& ArenaAllocator::operator=(ArenaAllocator&& other) noexcept {
    if (this != &other) {
        aligned_free_64(base_);
        base_ = other.base_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        peak_offset_ = other.peak_offset_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.peak_offset_ = 0;
    }
    return *this;
}

void* ArenaAllocator::alloc_raw(std::size_t bytes, std::size_t alignment) {
    if (bytes == 0) {
        return nullptr;
    }
    std::size_t aligned_offset = (offset_ + alignment - 1) & ~(alignment - 1);
    if (aligned_offset + bytes > capacity_) {
        throw std::runtime_error("ArenaAllocator out of memory");
    }
    void* ptr = base_ + aligned_offset;
    offset_ = aligned_offset + bytes;
    if (offset_ > peak_offset_) {
        peak_offset_ = offset_;
    }
    return ptr;
}

void ArenaAllocator::reset() noexcept {
    offset_ = 0;
}

} // namespace mini_infer
