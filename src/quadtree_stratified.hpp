#pragma once

#include "iid_query.hpp"
#include "paper_allocate.hpp"
#include "quad_tree.h"

#include <algorithm>
#include <random>
#include <vector>

inline double sample_quadtree_stratified(const QuadTree& tree, e2lsh::IidQuery& batch,
                                         std::mt19937_64& rng, int budget, const double* window,
                                         int dim, size_t size) {
  const auto& counts = tree.layer_counts();
  std::vector<double> masses(counts.size());
  for (size_t i = 0; i < counts.size(); ++i)
    masses[i] = counts[i] * tree.layer_width(static_cast<int>(i));
  const auto quotas = e2lsh::paperLayerAllocate(masses, budget);
  int draws = 0;
  for (size_t i = 0; i < counts.size(); ++i) draws += std::min(counts[i], quotas[i]);
  if (!draws) return 0;

  // The NN batch averages the draws, so scale each layer's coefficient by
  // the total draw count. Enumerated layers contribute their exact sum.
  batch.begin(draws);
  for (size_t i = 0; i < counts.size(); ++i) {
    const int n = counts[i], take = std::min(n, quotas[i]);
    if (!take) continue;
    const double weight = static_cast<double>(draws) * n / take;
    std::uniform_int_distribution<int> rank(0, n - 1);
    for (int j = 0; j < take; ++j)
      batch.add(tree.point_at_rank(static_cast<int>(i), take == n ? j : rank(rng)), weight);
  }
  return batch.evaluate(dim, window, size, [&](e2lsh::PointId id, double* row) {
    tree.copy_A_row(static_cast<int>(id), row);
  });
}
