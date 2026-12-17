#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace mini_infer {

/**
 * Cross-platform read-only memory-mapped file loader.
 * Maps model weights directly into virtual memory for zero-copy loading.
 */
class MMapFile {
public:
    MMapFile() = default;
    explicit MMapFile(const std::string& path);
    ~MMapFile();

    MMapFile(const MMapFile&) = delete;
    MMapFile& operator=(const MMapFile&) = delete;
    MMapFile(MMapFile&& other) noexcept;
    MMapFile& operator=(MMapFile&& other) noexcept;

    void open(const std::string& path);
    void close() noexcept;

    const uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    bool is_open() const noexcept { return data_ != nullptr; }

private:
    const uint8_t* data_ = nullptr;
    std::size_t size_    = 0;

#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_  = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace mini_infer
