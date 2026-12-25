#pragma once

#include "iid_query.hpp"
#include "paper_inputs.hpp"
#include "quad_tree.h"

#include <algorithm>
#include <cmath>
#include <vector>

inline int calculate_quadtree_depth(double aspect_ratio) {
  return static_cast<int>(std::ceil(std::log2(aspect_ratio)));
}

template <typename T>
inline double l2_f32(const float* anchor, const T* point, int dim) {
  double sum = 0;
  for (int j = 0; j < dim; ++j) {
    const double d = static_cast<double>(point[j]) - anchor[j];
    sum += d * d;
  }
  return std::sqrt(sum);
}

inline double diameter_2approx_flat(const StaticRows& a,
                                    const std::vector<std::vector<double>>& b) {
  const float* anchor = a.rows;
  double radius = 0;
  for (size_t i = 0; i < a.count; ++i)
    radius = std::max(radius, l2_f32(anchor, a.at(i * DIM), DIM));
  for (const auto& point : b) radius = std::max(radius, l2_f32(anchor, point.data(), DIM));
  return 2 * radius;
}

// Independent sampling from the global QuadTree weight distribution.
inline double sample_quadtree_flat(QuadTree& tree, e2lsh::IidQuery& batch, int budget,
                                   const double* window, int dim, size_t size) {
  if (tree.total_weight == 0) return 0;
  batch.begin(budget);
  int accepted = 0;
  for (int64_t attempt = 0; accepted < budget && attempt < int64_t(budget) * 1000; ++attempt) {
    int32_t node = tree.sample_by_weight();
    if (node < 0) continue;
    const double width = tree.node_width(node);
    while (node >= 0) {
      const int point = tree.node_single_A(node);
      if (point >= 0) {
        batch.add(static_cast<e2lsh::PointId>(point), tree.total_weight / width);
        ++accepted;
        break;
      }
      node = tree.sample_node_by_weight(node);
    }
  }
  return batch.evaluate(dim, window, size, [&](e2lsh::PointId id, double* row) {
    tree.copy_A_row(static_cast<int>(id), row);
  });
}
