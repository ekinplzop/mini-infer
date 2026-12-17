#include "mini_infer/mmap_file.h"

#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mini_infer {

MMapFile::MMapFile(const std::string& path) {
    open(path);
}

MMapFile::~MMapFile() {
    close();
}

MMapFile::MMapFile(MMapFile&& other) noexcept
    : data_(other.data_),
      size_(other.size_)
#ifdef _WIN32
      , file_handle_(other.file_handle_),
      map_handle_(other.map_handle_)
#else
      , fd_(other.fd_)
#endif
{
    other.data_ = nullptr;
    other.size_ = 0;
#ifdef _WIN32
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
}

MMapFile& MMapFile::operator=(MMapFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
#ifdef _WIN32
        file_handle_ = other.file_handle_;
        map_handle_ = other.map_handle_;
        other.file_handle_ = nullptr;
        other.map_handle_ = nullptr;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
    }
    return *this;
}

void MMapFile::open(const std::string& path) {
    close();
#ifdef _WIN32
    HANDLE fh = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("MMapFile: failed to open file: " + path);
    }

    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(fh, &file_size)) {
        CloseHandle(fh);
        throw std::runtime_error("MMapFile: failed to get file size: " + path);
    }
    if (file_size.QuadPart == 0) {
        CloseHandle(fh);
        throw std::runtime_error("MMapFile: file is empty: " + path);
    }

    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        throw std::runtime_error("MMapFile: CreateFileMappingA failed: " + path);
    }

    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        throw std::runtime_error("MMapFile: MapViewOfFile failed: " + path);
    }

    file_handle_ = fh;
    map_handle_ = mh;
    data_ = static_cast<const uint8_t*>(view);
    size_ = static_cast<std::size_t>(file_size.QuadPart);
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("MMapFile: failed to open file: " + path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("MMapFile: failed to stat non-empty file: " + path);
    }
    void* mapped = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("MMapFile: mmap failed: " + path);
    }
    fd_ = fd;
    data_ = static_cast<const uint8_t*>(mapped);
    size_ = static_cast<std::size_t>(st.st_size);
#endif
}

void MMapFile::close() noexcept {
#ifdef _WIN32
    if (data_) {
        UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_) {
        ::munmap(const_cast<uint8_t*>(data_), size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0;
}

} // namespace mini_infer
