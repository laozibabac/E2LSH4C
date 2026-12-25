#pragma once

#include <charconv>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace cli {

inline int positive(const std::string& key, const std::string& value) {
  int v;
  const char* last = value.data() + value.size();
  const auto r = std::from_chars(value.data(), last, v);
  if (r.ec != std::errc{} || r.ptr != last || v < 1)
    throw std::invalid_argument("invalid value for " + key);
  return v;
}

inline bool same_file(const std::string& lhs, const std::string& rhs) {
  namespace fs = std::filesystem;
  return fs::weakly_canonical(lhs) == fs::weakly_canonical(rhs) ||
         (fs::exists(lhs) && fs::exists(rhs) && fs::equivalent(lhs, rhs));
}

}  // namespace cli
