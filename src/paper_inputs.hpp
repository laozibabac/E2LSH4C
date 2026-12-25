#pragma once

#include "cli.hpp"
#include "os/mapped_file.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace paper {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Timing {
  double init_ms = 0, update_ms_total = 0, query_ms_total = 0;
  size_t update_ops = 0, queries = 0;

  void save(const std::string& path) const {
    std::ofstream f(path);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f << std::setprecision(17) << "{\n  \"init_ms\": " << init_ms
      << ",\n  \"update_ms_total\": " << update_ms_total << ",\n  \"update_ops\": " << update_ops
      << ",\n  \"query_ms_total\": " << query_ms_total << ",\n  \"queries\": " << queries
      << "\n}\n";
    f.close();
  }
};

struct Options {
  std::string dir, a_name, extra_a, mode, out, timing;
  size_t window = 0, interval = 0;
  int budget = 0;
  unsigned seed = 0;
  bool dual = false, pin_outlier = false, paired_sampling = false;
};

inline Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--dual-dynamic") {
      o.dual = true;
      continue;
    }
    if (flag == "--paired-sampling") {
      o.paired_sampling = true;
      continue;
    }
    if (++i == argc) throw std::invalid_argument("missing value for " + flag);
    const std::string value = argv[i];
    if (flag == "--data-dir")
      o.dir = value;
    else if (flag == "--a-name")
      o.a_name = value;
    else if (flag == "--extra-a")
      o.extra_a = value;
    else if (flag == "--mode")
      o.mode = value;
    else if (flag == "--window-size")
      o.window = cli::positive(flag, value);
    else if (flag == "--query-interval")
      o.interval = cli::positive(flag, value);
    else if (flag == "--seed")
      o.seed = cli::positive(flag, value);
    else if (flag == "--T")
      o.budget = cli::positive(flag, value);
    else if (flag == "--out")
      o.out = value;
    else if (flag == "--timing-out")
      o.timing = value;
    else
      throw std::invalid_argument("unknown option " + flag);
  }
  const auto is_input = [&](const std::string& path) {
    return cli::same_file(path, o.dir + "/" + o.a_name) ||
           cli::same_file(path, o.dir + "/query.f32bin") ||
           (!o.extra_a.empty() && cli::same_file(path, o.extra_a));
  };
  if (o.dir.empty() || o.a_name.empty() || !o.window || !o.interval || o.out.empty() ||
      o.timing.empty() || cli::same_file(o.out, o.timing) || is_input(o.out) || is_input(o.timing))
    throw std::invalid_argument("provide input names, window, interval and distinct output paths");
  if (o.paired_sampling && o.mode != "e2" && o.mode != "qt")
    throw std::invalid_argument("paired sampling requires an E2LSH or QuadTree index");
  if (!o.extra_a.empty() && (o.dual || o.paired_sampling ||
      (o.mode != "e2" && o.mode != "qt") || o.a_name.find("with_outlier") != std::string::npos))
    throw std::invalid_argument("--extra-a requires an unaugmented static A and mode e2 or qt");
  if (o.mode == "exact" && (o.budget || o.seed))
    throw std::invalid_argument("exact runs take no sampling arguments");
  if (o.mode != "exact" && (!o.budget || o.seed < 1 || o.seed > 5))
    throw std::invalid_argument("samplers require a positive budget and seed 1 to 5");
  o.pin_outlier = o.dual && o.a_name.find("with_outlier") != std::string::npos;
  return o;
}

// Each f32bin starts with two little-endian uint64 values (rows and dimension).
struct Matrix {
  e2lsh::os::MappedFile file;
  size_t n, d;
  const float* rows;

  explicit Matrix(const std::string& path) {
    if (!file.openRead(path) || file.size() < 16) throw std::runtime_error("cannot read " + path);
    const auto* header = static_cast<const uint64_t*>(file.data());
    n = header[0];
    d = header[1];
    if (!n || n > 1'000'001 || !d || d > 960 || file.size() != 16 + n * d * sizeof(float))
      throw std::runtime_error("unexpected f32bin shape: " + path);
    rows = reinterpret_cast<const float*>(header + 2);
  }

  const float* row(size_t index) const { return rows + index * d; }

  void get(size_t index, std::vector<double>& dst) const {
    std::copy_n(row(index), d, dst.begin());
  }
};

// Merge the streams by relative progress, breaking ties in favor of A.
inline bool take_a(bool dual, size_t ai, size_t bi, size_t na, size_t nb) {
  return dual && ai < na && (bi == nb || (ai + 1ULL) * nb <= (bi + 1ULL) * na);
}

}  // namespace paper
