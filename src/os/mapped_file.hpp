#pragma once

#include <windows.h>
#include <cstddef>
#include <string>

namespace e2lsh::os {

// Mapped input pages contribute to the process working set as they are read.
class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile() {
    if (view_) UnmapViewOfFile(view_);
  }

  bool openRead(const std::string& path) {
    if (view_) return false;
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER bytes;
    if (GetFileSizeEx(file, &bytes) && bytes.QuadPart > 0) {
      size_ = static_cast<std::size_t>(bytes.QuadPart);
      HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
      if (mapping) {
        view_ = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
      }
    }
    CloseHandle(file);
    return view_ != nullptr;
  }

  const void* data() const { return view_; }
  std::size_t size() const { return size_; }

 private:
  const void* view_ = nullptr;
  std::size_t size_ = 0;
};
}  // namespace e2lsh::os
