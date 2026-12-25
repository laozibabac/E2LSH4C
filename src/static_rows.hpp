#pragma once

#include <cstddef>

// Logical rows of A. An optional second mapping holds only the added outliers.
// Offsets are measured in float coordinates, as in the sampling index.
struct StaticRows {
  const float* rows = nullptr;
  std::size_t count = 0;
  const float* extra = nullptr;
  std::size_t split = 0;

  const float* at(std::size_t offset) const {
    return extra && offset >= split ? extra + (offset - split) : rows + offset;
  }

  explicit operator bool() const { return rows != nullptr; }
};
