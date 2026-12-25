// Offline exact directed Chamfer values for static A and a large FIFO B.
#include "large_window_nn.hpp"
#include "large_window_options.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Buffer = std::vector<double, e2lsh::AlignedAlloc<double>>;
constexpr double inf = std::numeric_limits<double>::infinity();

// Read only the requested block. Even a multi-GiB B is never mapped in full.
struct Matrix {
  std::ifstream input;
  std::size_t n, d;
  std::vector<float> scratch;

  explicit Matrix(const std::string& path) : input(path, std::ios::binary) {
    input.exceptions(std::ios::failbit | std::ios::badbit);
    std::uint64_t header[2];
    input.read(reinterpret_cast<char*>(header), sizeof(header));
    n = header[0];
    d = header[1];
    if (!n || n > 1'000'000 || (d != 128 && d != 784 && d != 960) ||
        std::filesystem::file_size(path) != sizeof(header) + n * d * sizeof(float))
      throw std::runtime_error("invalid f32bin shape: " + path);
  }

  void read(std::size_t start, std::size_t count, double* dest) {
    scratch.resize(count * d);
    input.seekg(16 + start * d * sizeof(float));
    input.read(reinterpret_cast<char*>(scratch.data()), scratch.size() * sizeof(float));
    for (std::size_t i = 0; i < scratch.size(); ++i) {
      if (!std::isfinite(scratch[i])) throw std::runtime_error("non-finite coordinate");
      dest[i] = scratch[i];
    }
  }
};

void run(const std::string& apath, const std::string& bpath, std::size_t w, std::size_t u,
         const std::string& output) {
  Matrix a(apath), b(bpath);
  if (a.d != b.d || w >= b.n || u >= b.n)
    throw std::runtime_error("incompatible dimensions or empty query schedule");

  // The paper harness queries after insertion and expiration at zero-based
  // steps s >= w divisible by u. Each such snapshot is B[s+1-w, s+1).
  std::vector<std::size_t> steps, cuts;
  for (std::size_t s = (w + u - 1) / u * u; s < b.n; s += u) {
    steps.push_back(s);
    cuts.push_back(s + 1 - w);
    cuts.push_back(s + 1);
  }
  if (steps.empty()) throw std::runtime_error("empty query schedule");
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

  const std::size_t block =
      std::max<std::size_t>(4, 4 * ((256 * 1024) / (4 * sizeof(double) * a.d)));
  Buffer left(a.n * a.d), right(block * b.d);
  for (std::size_t i = 0; i < a.n; i += block)
    a.read(i, std::min(block, a.n - i), left.data() + i * a.d);
  Buffer sqmin(a.n), by_query(a.n * steps.size(), inf);

  // Every snapshot is a union of whole intervals. Process each B point in
  // the union once and propagate its interval's per-A minima to all owners.
  for (std::size_t part = 1; part < cuts.size(); ++part) {
    const std::size_t begin = cuts[part - 1], end = cuts[part];
    const auto first = std::lower_bound(steps.begin(), steps.end(), begin);
    const auto last = std::lower_bound(first, steps.end(), begin + w);
    if (first == last) continue;
    std::fill(sqmin.begin(), sqmin.end(), inf);
    for (std::size_t j = begin; j < end; j += block) {
      const auto count = std::min(block, end - j);
      b.read(j, count, right.data());
      e2lsh::simd_l2::update_minima(left.data(), a.n, right.data(), count, int(a.d), sqmin.data());
    }
    for (auto it = first; it != last; ++it) {
      double* dst = by_query.data() + (it - steps.begin()) * a.n;
      for (std::size_t i = 0; i < a.n; ++i) dst[i] = std::min(dst[i], sqmin[i]);
    }
  }

  std::ofstream out(output);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << "step,chamfer\n" << std::setprecision(17);
  for (std::size_t q = 0; q < steps.size(); ++q) {
    long double sum = 0;
    for (std::size_t i = 0; i < a.n; ++i) sum += std::sqrt(by_query[q * a.n + i]);
    if (!std::isfinite(sum)) throw std::runtime_error("incomplete window");
    out << steps[q] << ',' << static_cast<double>(sum) << '\n';
  }
  out.close();
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto c = large_window::parse<false>(argc, argv);
    run(c.a, c.b, c.window, c.interval, c.out);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "large_window_truth: " << error.what() << '\n';
    return 1;
  }
}
