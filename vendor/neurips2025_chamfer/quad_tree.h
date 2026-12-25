#pragma once

// Adapted from Goranci, Jiang, Kiss, Szilagyi and Yang,
// "Fully Dynamic Algorithms for Chamfer Distance" (NeurIPS 2025).

#include <vector>
#include <unordered_map>
#include <memory>
#include <bitset>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <cmath>
#include "balanced_binary_tree.h"
#include "static_rows.hpp"
#include <cstddef>

// B IDs occupy a separate range from the zero-based A row numbers.
inline constexpr int B_ID_shift = 10'000'001;
inline constexpr std::size_t DIM = CHAMFER_DIM;
double qt_spatial_scan_ms();

// Both the random shift and independent samples use this seed.
void seed_quadtree_rng(unsigned long seed);

// A is memory mapped. B is either resident or read through the large-window cache.
struct CoordAccess {
  void* context = nullptr;
  void (*read_b)(void*, size_t, double*) = nullptr;
  StaticRows A;
  const std::vector<std::vector<double>>* Bn = nullptr;
  int nB = 0;
  int dim = 0;
};

class QuadTree {
 public:
  QuadTree(int d, double delta, int max_depth);
  // Layer 0 is the finest cell. Ranks within a layer are zero-based.
  const std::vector<int>& layer_counts() const { return layer_counts_; }
  double layer_width(int layer) const { return std::ldexp(delta, layer - max_depth); }
  int point_at_rank(int layer, int rank) const;
  int active_a_count() const { return root_ < 0 ? 0 : nodes_[root_].A_count; }
  void bind(const CoordAccess& coords);
  void build_from_bound();
  // Returns a node index, or -1.
  int32_t sample_by_weight();
  int32_t sample_node_by_weight(int32_t node);
  double node_width(int32_t node) const;
  int node_single_A(int32_t node) const;
  // Maintain the extra global weight sampler for paired measurements.
  void enable_iid() { iid_ = true; }
  void copy_A_row(int index, double* dst) const;
  void insert_id(char label, int point_i);
  void remove_id(char label, int point_i);
  double total_weight = 0.0;

 private:
  AVLTree weight_tree;
  struct Node {
    int32_t parent = -1;
    // Unary child index, or slot in multis_ when multi != 0.
    int32_t child_or_slot = -1;
    int32_t point_id = 0;
    int32_t single_A = -1;
    int32_t A_count = 0;
    int32_t B_count = 0;
    int32_t match_count = 0;
    int16_t depth = 0;
    uint8_t is_leaf = 0;
    uint8_t multi = 0;
    double width = 0.0;
    double tree_weight = 0.0;
    double node_total_weight = 0.0;
  };
  struct Multi {
    std::unordered_map<std::bitset<DIM>, int32_t> kids;
    AVLTree sampler;
  };

  int dim = 0;
  double delta = 0.0;
  int max_depth = 0;
  int32_t root_ = -1;
  CoordAccess coord_{};
  std::vector<double> random_shift;
  std::vector<double> root_origin;
  std::vector<double> point_buf_;
  std::vector<double> origin_buf_;
  std::vector<double> repr_buf_;
  // Immutable source IDs let the stream expire a point by its leaf handle.
  std::vector<int32_t> leaf_a_, leaf_b_;
  struct Split {
    int32_t parent = -1, unary = -1;
    std::bitset<DIM> key;
    std::vector<double> snapped;
  };
  std::vector<Split> splits_;
  Split& split(int32_t parent);
  void split_bits(const double* point, const Split& cell, std::bitset<DIM>& out) const;
  std::vector<Node> nodes_;
  std::vector<Multi> multis_;
  std::vector<AVLTree> layer_trees_;
  std::vector<int> layer_counts_;
  bool iid_ = false;
  // Singletons already have single_A. Store ID lists only for colliding leaves.
  std::unordered_map<int32_t, std::vector<int>> multi_leaf_ids_;
  void forget_leaf_id(int32_t leaf, int id);

  void read_id(int id_in_depth, double* dst) const;
  int32_t make_node(int depth, int point_id, double width, int32_t parent);
  void upgrade(int32_t parent, int32_t existing, const std::bitset<DIM>& existing_key);
  int32_t find_child(int32_t parent, const std::bitset<DIM>& key);
  bool children_empty(int32_t node) const;
  void unlink_child(int32_t parent, int32_t child);
  void sampler_remove(int32_t parent, int32_t child, double weight);
  void sampler_insert(int32_t parent, int32_t child, double weight);
  void touch_weight(int32_t node, double old_weight, double new_weight, int old_matches);
  int32_t insert_recursive(int32_t node, const double* point, int depth, int point_id);
  void insert_update_A(int32_t node, int C, int ai);
  void insert_update_B(int32_t node, int C);
  void delete_update_A(int32_t node, int C);
  void delete_update_B(int32_t node, int C);
  template <typename Fn>
  void for_each_child(int32_t node, Fn&& fn) const;
};
