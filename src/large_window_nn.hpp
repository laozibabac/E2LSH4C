#pragma once

#include "simd_l2.hpp"

namespace e2lsh::simd_l2 {

#if defined(__AVX512F__)
namespace large_window_detail {

// Each accumulator follows squared_l2_avx512's FMA order and reduction.
// Four samples share each B load and four B points share each sample load.
inline void tile4x4(const double* a, const double* b, double* best, std::size_t D) {
  __m512d sums[4][4] = {};
  for (std::size_t k = 0; k < D; k += 8) {
    __m512d v[4];
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) v[j] = _mm512_loadu_pd(b + j * D + k);
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
      const auto u = _mm512_loadu_pd(a + i * D + k);
#pragma GCC unroll 4
      for (int j = 0; j < 4; ++j) {
        const auto delta = _mm512_sub_pd(u, v[j]);
        sums[i][j] = _mm512_fmadd_pd(delta, delta, sums[i][j]);
      }
    }
  }
#pragma GCC unroll 4
  for (int i = 0; i < 4; ++i) {
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      best[i] = std::min(best[i], _mm512_reduce_add_pd(sums[i][j]));
    }
  }
}
}  // namespace large_window_detail
#endif

// Update each query's squared minimum against one contiguous block of B.
// All three Table 6 dimensions are divisible by eight.
inline void update_minima(const double* a, std::size_t na, const double* b, std::size_t nb, int d,
                          double* best) {
  std::size_t i = 0;
#if defined(__AVX512F__)
  for (; i + 4 <= na; i += 4) {
    std::size_t j = 0;
    for (; j + 4 <= nb; j += 4) large_window_detail::tile4x4(a + i * d, b + j * d, best + i, d);
    for (; j < nb; ++j)
      for (std::size_t r = i; r < i + 4; ++r)
        best[r] = std::min(best[r], squared_l2(a + r * d, b + j * d, d));
  }
#endif
  for (; i < na; ++i)
    for (std::size_t j = 0; j < nb; ++j)
      best[i] = std::min(best[i], squared_l2(a + i * d, b + j * d, d));
}

inline void large_batch_nn(const double* rows, std::size_t nq, int dim, const double* window,
                           std::size_t nb, double* distances) {
  // Each B block stays within 240 KiB and is used by all samples in this snapshot.
  const std::size_t block = 4 * ((240 * 1024) / (4 * sizeof(double) * dim));
  std::fill_n(distances, nq, std::numeric_limits<double>::infinity());
  for (std::size_t i = 0; i < nb; i += block)
    update_minima(rows, nq, window + i * dim, std::min(block, nb - i), dim, distances);
  for (std::size_t i = 0; i < nq; ++i) distances[i] = std::sqrt(distances[i]);
}

}  // namespace e2lsh::simd_l2
