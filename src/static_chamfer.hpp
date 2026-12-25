#pragma once

#include "paper_inputs.hpp"
#include "simd_l2.hpp"
#include <limits>

namespace paper {

static double squared_l2_f32(const float* a, const float* b, int dim) {
#if defined(__AVX2__)
  __m256 acc = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= dim; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    __m256 vb = _mm256_loadu_ps(b + i);
    __m256 d = _mm256_sub_ps(va, vb);
#if defined(__FMA__)
    acc = _mm256_fmadd_ps(d, d, acc);
#else
    acc = _mm256_add_ps(acc, _mm256_mul_ps(d, d));
#endif
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, acc);
  double s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
  for (; i < dim; ++i) {
    double d = static_cast<double>(a[i] - b[i]);
    s += d * d;
  }
  return s;
#else
  double s = 0.0;
  for (int i = 0; i < dim; ++i) {
    double d = static_cast<double>(a[i] - b[i]);
    s += d * d;
  }
  return s;
#endif
}

// Static A stays mapped as float32. Scan it once per new B point and
// rescan the active window only for rows whose previous nearest point left.
inline void static_exact(const Options& o, std::ostream& out, Timing& times) {
  const auto init_start = Clock::now();
  const Matrix a(o.dir + "/" + o.a_name);
  const Matrix source(o.dir + "/query.f32bin");
  if (source.d != a.d || source.n <= o.window) throw std::runtime_error("invalid static input");
  const size_t n = a.n;
  const int dim = static_cast<int>(a.d);
  std::vector<float> b(source.rows, source.rows + source.n * source.d);
  constexpr double inf = std::numeric_limits<double>::infinity();
  std::vector<double> min_sq(n, inf), min_dist(n, inf);
  std::vector<size_t> nearest(n, SIZE_MAX);
  double sum = 0;
  for (size_t step = 0; step < source.n; ++step) {
    const float* row = b.data() + step * dim;
    const auto update = step >= o.window ? Clock::now() : Clock::time_point{};
    double delta = 0;
#pragma omp parallel for schedule(static) reduction(+ : delta)
    for (size_t i = 0; i < n; ++i) {
      const double sq = squared_l2_f32(a.row(i), row, dim);
      if (sq < min_sq[i]) {
        const double d = std::sqrt(sq);
        delta += min_dist[i] == inf ? d : d - min_dist[i];
        min_dist[i] = d;
        min_sq[i] = sq;
        nearest[i] = step;
      }
    }
    sum += delta;
    if (step >= o.window) {
      const size_t expired = step - o.window;
      std::vector<size_t> affected;
      affected.reserve(n / 16 + 1);
      for (size_t i = 0; i < n; ++i) {
        if (nearest[i] != expired) continue;
        sum -= min_dist[i];
        affected.push_back(i);
      }
      double add = 0;
#pragma omp parallel for schedule(static) reduction(+ : add)
      for (size_t r = 0; r < affected.size(); ++r) {
        const size_t i = affected[r];
        double best = inf;
        for (size_t j = expired + 1; j <= step; ++j) {
          const double sq = squared_l2_f32(a.row(i), b.data() + j * dim, dim);
          if (sq < best) {
            best = sq;
            nearest[i] = j;
          }
        }
        min_sq[i] = best;
        min_dist[i] = std::sqrt(best);
        add += min_dist[i];
      }
      sum += add;
      times.update_ms_total += elapsed_ms(update);
      ++times.update_ops;
    }
    if (step + 1 == o.window) times.init_ms = elapsed_ms(init_start);
    if (step >= o.window && step % o.interval == 0) {
      const auto query = Clock::now();
      const double value = sum;
      times.query_ms_total += elapsed_ms(query);
      out << step << ',' << value << '\n';
      ++times.queries;
    }
  }
}
}  // namespace paper
