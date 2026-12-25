#include "quad_tree.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <random>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

using namespace std;

static std::mt19937 gen_sample(42);

void seed_quadtree_rng(unsigned long seed) { gen_sample.seed(seed); }

QuadTree::QuadTree(int d, double delta, int max_depth)
    : dim(d), delta(delta), max_depth(max_depth) {
  if (d != int(DIM) || max_depth < 1 || !isfinite(delta) || delta <= 0)
    throw invalid_argument("invalid quadtree dimensions");
  uniform_real_distribution<double> dist(0.0, delta / 2);
  random_shift.resize(static_cast<size_t>(dim));
  for (int i = 0; i < dim; ++i) random_shift[static_cast<size_t>(i)] = dist(gen_sample);
  point_buf_.assign(static_cast<size_t>(dim), 0.0);
  origin_buf_.assign(static_cast<size_t>(dim), 0.0);
  repr_buf_.assign(static_cast<size_t>(dim), 0.0);
  layer_counts_.resize(max_depth + 1);
  layer_trees_.resize(max_depth + 1);
}

void QuadTree::bind(const CoordAccess& coords) {
  if (coords.dim != dim || !coords.A || !coords.A.count || !coords.nB ||
      bool(coords.read_b) == bool(coords.Bn))
    throw invalid_argument("invalid quadtree input");
  coord_ = coords;
}

void QuadTree::read_id(int id_in_depth, double* dst) const {
  const int d = dim;
  if (id_in_depth >= B_ID_shift) {
    const int b = id_in_depth - B_ID_shift;
    if (coord_.read_b) {
      coord_.read_b(coord_.context, static_cast<size_t>(b), dst);
    } else {
      const auto& src = (*coord_.Bn)[static_cast<size_t>(b)];
      for (int i = 0; i < d; ++i) dst[i] = src[static_cast<size_t>(i)];
    }
  } else {
    const float* src = coord_.A.at(static_cast<size_t>(id_in_depth) * static_cast<size_t>(d));
    for (int i = 0; i < d; ++i) dst[i] = static_cast<double>(src[i]);
  }
}

void QuadTree::copy_A_row(int index, double* dst) const { read_id(index, dst); }

// Bounded cache of exact split planes. Node numbers are never reused during
// a replay. Keep the original floor, multiplication and addition in order.
QuadTree::Split& QuadTree::split(int32_t parent) {
  Split& cell = splits_[parent % splits_.size()];
  if (cell.parent == parent) return cell;
  cell.parent = parent;
  cell.unary = -1;
  cell.snapped.resize(dim);
  const auto& n = nodes_[parent];
  read_id(n.point_id, origin_buf_.data());
  const double width = n.width;
  for (int i = 0; i < dim; ++i) {
    const double delta_i = origin_buf_[i] - root_origin[i];
    cell.snapped[i] = std::floor(delta_i / width) * width + root_origin[i];
  }
  return cell;
}

void QuadTree::split_bits(const double* point, const Split& cell, std::bitset<DIM>& out) const {
  const double width = nodes_[cell.parent].width;
  const double half = width / 2.0;
  int i = 0;
#if defined(__AVX2__) && defined(__GLIBCXX__)
  // In libstdc++ on little-endian x86 the low bit of byte zero is bit 0.
  // Compare the same rounded difference to half instead of dividing by it.
  std::array<unsigned char, sizeof(out)> bytes{};
  const auto h = _mm256_set1_pd(half);
  const auto hi = _mm256_set1_pd(width);
  const auto lo = _mm256_set1_pd(-half);
  auto bad = _mm256_setzero_pd();
  for (; i + 8 <= dim; i += 8) {
    const auto x =
        _mm256_sub_pd(_mm256_loadu_pd(point + i), _mm256_loadu_pd(cell.snapped.data() + i));
    const auto y =
        _mm256_sub_pd(_mm256_loadu_pd(point + i + 4), _mm256_loadu_pd(cell.snapped.data() + i + 4));
    bad = _mm256_or_pd(bad, _mm256_cmp_pd(_mm256_min_pd(x, y), lo, _CMP_LE_OQ));
    bad = _mm256_or_pd(bad, _mm256_cmp_pd(_mm256_max_pd(x, y), hi, _CMP_GE_OQ));
    bytes[i / 8] = _mm256_movemask_pd(_mm256_cmp_pd(x, h, _CMP_GE_OQ)) |
                   (_mm256_movemask_pd(_mm256_cmp_pd(y, h, _CMP_GE_OQ)) << 4);
  }
  if (_mm256_movemask_pd(bad)) throw invalid_argument("invalid QT split");
  std::memcpy(static_cast<void*>(&out), bytes.data(), sizeof(out));
#else
  out.reset();
#endif
  for (; i < dim; ++i) {
    const int bit = static_cast<int>((point[i] - cell.snapped[i]) / half);
    if (bit != 0 && bit != 1) throw invalid_argument("invalid QT split");
    out[i] = bit;
  }
}

int32_t QuadTree::make_node(int depth, int point_id, double width, int32_t parent) {
  Node n;
  n.parent = parent;
  n.point_id = point_id;
  n.depth = static_cast<int16_t>(depth);
  n.width = width;
  nodes_.push_back(n);
  return static_cast<int32_t>(nodes_.size() - 1);
}

void QuadTree::upgrade(int32_t parent, int32_t existing, const std::bitset<DIM>& existing_key) {
  Node& p = nodes_[static_cast<size_t>(parent)];
  Multi m;
  m.kids.emplace(existing_key, existing);
  const Node& c = nodes_[static_cast<size_t>(existing)];
  if (c.B_count == 0)
    m.sampler.insert(make_pair(c.depth, c.point_id), static_cast<double>(c.A_count), existing);
  p.multi = 1;
  p.child_or_slot = static_cast<int32_t>(multis_.size());
  multis_.push_back(std::move(m));
}

int32_t QuadTree::find_child(int32_t parent, const std::bitset<DIM>& key) {
  const Node& p = nodes_[static_cast<size_t>(parent)];
  const auto& kids = multis_[p.child_or_slot].kids;
  auto it = kids.find(key);
  return it == kids.end() ? -1 : it->second;
}

bool QuadTree::children_empty(int32_t node) const {
  const Node& n = nodes_[static_cast<size_t>(node)];
  if (n.multi) return multis_[static_cast<size_t>(n.child_or_slot)].kids.empty();
  return n.child_or_slot < 0;
}

void QuadTree::unlink_child(int32_t parent, int32_t child) {
  Node& p = nodes_[static_cast<size_t>(parent)];
  if (p.multi) {
    auto& kids = multis_[static_cast<size_t>(p.child_or_slot)].kids;
    for (auto it = kids.begin(); it != kids.end(); ++it) {
      if (it->second == child) {
        kids.erase(it);
        return;
      }
    }
    throw std::logic_error("prune: child node not found in parent->children map");
  }
  if (p.child_or_slot != child)
    throw std::logic_error("prune: child node not found in parent->children map");
  p.child_or_slot = -1;
}

void QuadTree::sampler_remove(int32_t parent, int32_t child, double weight) {
  if (!(weight > 1e-4)) return;
  const Node& p = nodes_[static_cast<size_t>(parent)];
  if (!p.multi) return;
  const Node& c = nodes_[static_cast<size_t>(child)];
  multis_[static_cast<size_t>(p.child_or_slot)].sampler.remove(make_pair(c.depth, c.point_id),
                                                               weight);
}

void QuadTree::sampler_insert(int32_t parent, int32_t child, double weight) {
  if (!(weight > 1e-4)) return;
  const Node& p = nodes_[static_cast<size_t>(parent)];
  if (!p.multi) return;
  const Node& c = nodes_[static_cast<size_t>(child)];
  multis_[static_cast<size_t>(p.child_or_slot)].sampler.insert(make_pair(c.depth, c.point_id),
                                                               weight, child);
}

void QuadTree::touch_weight(int32_t node, double old_weight, double new_weight, int old_matches) {
  nodes_[static_cast<size_t>(node)].tree_weight = new_weight;
  const Node& n = nodes_[node];
  if (n.match_count != old_matches) {
    const int layer = max_depth - n.depth;
    auto key = make_pair(layer, node);
    layer_trees_[layer].remove(key, old_matches);
    layer_trees_[layer].insert(key, n.match_count, node);
    layer_counts_[layer] += n.match_count - old_matches;
  }
  if (iid_ && fabs(old_weight - new_weight) > 1e-4) {
    auto id = make_pair(static_cast<int>(n.depth), n.point_id);
    weight_tree.remove(id, old_weight);
    weight_tree.insert(id, new_weight, node);
  }
}

template <typename Fn>
void QuadTree::for_each_child(int32_t node, Fn&& fn) const {
  const Node& n = nodes_[static_cast<size_t>(node)];
  if (n.multi) {
    for (const auto& kv : multis_[static_cast<size_t>(n.child_or_slot)].kids) fn(kv.second);
  } else if (n.child_or_slot >= 0) {
    fn(n.child_or_slot);
  }
}

static double scan_time_ms = 0;
double qt_spatial_scan_ms() { return scan_time_ms; }
void QuadTree::build_from_bound() {
  if (!coord_.A || root_ >= 0) throw std::logic_error("bind inputs before building one QuadTree");
  const int nA = static_cast<int>(coord_.A.count), nB = coord_.nB;
  vector<double> min_corner(static_cast<size_t>(dim), numeric_limits<double>::max());
  auto scan = [&](int n, bool is_b) {
    for (int r = 0; r < n; ++r) {
      read_id(is_b ? r + B_ID_shift : r, point_buf_.data());
      for (int i = 0; i < dim; ++i)
        min_corner[static_cast<size_t>(i)] =
            min(min_corner[static_cast<size_t>(i)], point_buf_[static_cast<size_t>(i)]);
    }
  };
  const auto before_scan = std::chrono::steady_clock::now();
  scan(nA, false);
  scan(nB, true);
  scan_time_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_scan)
          .count();
  root_origin.resize(static_cast<size_t>(dim));
  for (int i = 0; i < dim; ++i)
    root_origin[static_cast<size_t>(i)] =
        min_corner[static_cast<size_t>(i)] - random_shift[static_cast<size_t>(i)];

  const size_t guess =
      static_cast<size_t>(std::max(nA + nB, 1)) * static_cast<size_t>(std::max(max_depth, 1)) + 8;
  leaf_a_.assign(nA, -1);
  leaf_b_.assign(nB, -1);
  splits_.resize(1024);
  nodes_.reserve(guess);
  root_ = make_node(0, 0, delta, -1);
}

double QuadTree::node_width(int32_t node) const { return nodes_[static_cast<size_t>(node)].width; }

int QuadTree::node_single_A(int32_t node) const {
  const auto& n = nodes_[static_cast<size_t>(node)];
  if (n.is_leaf && n.A_count > 1)
    return multi_leaf_ids_.at(node).at(
        std::uniform_int_distribution<int>(0, n.A_count - 1)(gen_sample));
  return n.single_A;
}

int32_t QuadTree::sample_node_by_weight(int32_t node) {
  if (node < 0) return -1;
  Node& n = nodes_[static_cast<size_t>(node)];
  if (n.node_total_weight <= 0) return -1;
  std::uniform_real_distribution<> dis(0.0, n.node_total_weight);
  const double random_weight = dis(gen_sample);
  if (random_weight <= 0.0) return -1;
  if (!n.multi) {
    if (n.child_or_slot < 0) return -1;
    const Node& c = nodes_[static_cast<size_t>(n.child_or_slot)];
    const double w = c.B_count == 0 ? static_cast<double>(c.A_count) : 0.0;
    if (!(w > 1e-4) || random_weight > w) return -1;
    return n.child_or_slot;
  }
  std::shared_ptr<BBTNode> sampled =
      multis_[static_cast<size_t>(n.child_or_slot)].sampler.sample(random_weight);
  return sampled ? sampled->hst_index : -1;
}

int32_t QuadTree::sample_by_weight() {
  if (root_ < 0 || total_weight <= 0) return -1;
  std::uniform_real_distribution<> dis(0.0, total_weight);
  const double random_weight = dis(gen_sample);
  std::shared_ptr<BBTNode> result = weight_tree.sample(random_weight);
  return result ? result->hst_index : -1;
}

// On these samplers weights are integer point counts. Carry the offset inside
// the selected node into its child sampler to obtain a bijection with A IDs.
static int32_t select_count_rank(const AVLTree& tree, int& rank) {
  auto* node = tree.root.get();
  while (node) {
    const int left = node->left ? static_cast<int>(node->left->subtree_weight_sum) : 0;
    if (rank < left) {
      node = node->left.get();
    } else {
      rank -= left;
      const int count = static_cast<int>(node->weight);
      if (rank < count) return node->hst_index;
      rank -= count;
      node = node->right.get();
    }
  }
  throw logic_error("quadtree count index does not cover rank");
}

int QuadTree::point_at_rank(int layer, int rank) const {
  if (rank < 0 || rank >= layer_counts_.at(layer)) throw out_of_range("quadtree layer rank");
  int32_t index = select_count_rank(layer_trees_[layer], rank);
  for (;;) {
    const Node& n = nodes_[index];
    if (n.A_count == 1) return n.single_A;
    if (n.is_leaf) return multi_leaf_ids_.at(index).at(rank);
    index = n.multi ? select_count_rank(multis_[n.child_or_slot].sampler, rank) : n.child_or_slot;
    if (index < 0) throw logic_error("quadtree rank descent reached empty child");
  }
}

void QuadTree::forget_leaf_id(int32_t leaf, int id) {
  Node& n = nodes_[leaf];
  if (n.A_count <= 1) return;
  auto& ids = multi_leaf_ids_.at(leaf);
  auto found = find(ids.begin(), ids.end(), id);
  if (found == ids.end()) throw logic_error("missing quadtree leaf ID");
  *found = ids.back();
  ids.pop_back();
  n.single_A = ids.front();
  if (ids.size() == 1) multi_leaf_ids_.erase(leaf);
}

void QuadTree::insert_update_A(int32_t node, int C, int ai) {
  if (nodes_[node].A_count > 0) {
    auto& ids = multi_leaf_ids_[node];
    if (ids.empty()) ids.push_back(nodes_[node].single_A);
    ids.push_back(ai);
  }
  while (node >= 0) {
    Node& n = nodes_[static_cast<size_t>(node)];
    if (n.A_count != 0 && n.is_leaf) n.single_A = ai;
    if (n.A_count == 0)
      n.single_A = ai;
    else if (n.A_count == 1 && !n.is_leaf)
      n.single_A = -1;
    n.A_count += 1;
    if (n.parent >= 0 && n.B_count == 0) {
      const double old_weight = static_cast<double>(n.A_count - 1);
      const double new_weight = static_cast<double>(n.A_count);
      sampler_remove(n.parent, node, old_weight);
      sampler_insert(n.parent, node, new_weight);
      nodes_[static_cast<size_t>(n.parent)].node_total_weight += 1;
    }
    const int old_matches = n.match_count;
    if (n.B_count > 0 && C == 1) {
      n.match_count += 1;
      C = 0;
    }
    const double old_weight = n.tree_weight;
    total_weight -= old_weight;
    const double new_weight = n.width * n.match_count;
    total_weight += new_weight;
    touch_weight(node, old_weight, new_weight, old_matches);
    node = nodes_[static_cast<size_t>(node)].parent;
  }
}

void QuadTree::insert_update_B(int32_t node, int C) {
  const int old_matches = nodes_[node].match_count;
  nodes_[static_cast<size_t>(node)].B_count += 1;
  if (nodes_[static_cast<size_t>(node)].B_count == 1) {
    nodes_[static_cast<size_t>(node)].match_count = nodes_[static_cast<size_t>(node)].A_count - C;
    C = nodes_[static_cast<size_t>(node)].A_count;
  } else {
    nodes_[static_cast<size_t>(node)].match_count -= C;
    C = 0;
  }
  const int32_t parent = nodes_[static_cast<size_t>(node)].parent;
  if (parent >= 0 && nodes_[static_cast<size_t>(node)].B_count == 1) {
    sampler_remove(parent, node, static_cast<double>(nodes_[static_cast<size_t>(node)].A_count));
    nodes_[static_cast<size_t>(parent)].node_total_weight -=
        nodes_[static_cast<size_t>(node)].A_count;
  }
  const double old_weight = nodes_[static_cast<size_t>(node)].tree_weight;
  total_weight -= old_weight;
  const double new_weight =
      nodes_[static_cast<size_t>(node)].width * nodes_[static_cast<size_t>(node)].match_count;
  total_weight += new_weight;
  touch_weight(node, old_weight, new_weight, old_matches);
  if (parent >= 0) insert_update_B(parent, C);
}

void QuadTree::insert_id(char label, int point_i) {
  read_id(point_i, point_buf_.data());
  const int32_t leaf = insert_recursive(root_, point_buf_.data(), 0, point_i);
  if (label == 'A')
    leaf_a_.at(point_i) = leaf;
  else if (label == 'B')
    leaf_b_.at(point_i - B_ID_shift) = leaf;
  if (label == 'A')
    insert_update_A(leaf, 1, point_i);
  else if (label == 'B')
    insert_update_B(leaf, 0);
  else
    throw std::invalid_argument("Error: wrong label. Valid labels are 'A' or 'B'.");
}

int32_t QuadTree::insert_recursive(int32_t node, const double* point, int depth, int point_id) {
  if (depth >= max_depth) {
    nodes_[static_cast<size_t>(node)].is_leaf = 1;
    return node;
  }
  // A fresh unary suffix needs no keys until another point visits it.
  if (nodes_[node].child_or_slot < 0) {
    while (depth < max_depth) {
      const auto child = make_node(++depth, point_id, nodes_[node].width / 2.0, node);
      nodes_[node].child_or_slot = child;
      node = child;
    }
    nodes_[node].is_leaf = 1;
    return node;
  }
  std::bitset<DIM> key;
  auto& cell = split(node);
  split_bits(point, cell, key);
  int32_t child = nodes_[node].child_or_slot;
  if (nodes_[node].multi)
    child = find_child(node, key);
  else {
    if (cell.unary != child) {
      read_id(nodes_[child].point_id, repr_buf_.data());
      split_bits(repr_buf_.data(), cell, cell.key);
      cell.unary = child;
    }
    if (key != cell.key) {
      upgrade(node, child, cell.key);
      child = -1;
    }
  }
  if (child < 0) {
    const double new_width = nodes_[static_cast<size_t>(node)].width / 2.0;
    child = make_node(depth + 1, point_id, new_width, node);
    multis_[nodes_[node].child_or_slot].kids.emplace(key, child);
  }
  return insert_recursive(child, point, depth + 1, point_id);
}

void QuadTree::remove_id(char label, int point_i) {
  auto& handle = label == 'A' ? leaf_a_.at(point_i) : leaf_b_.at(point_i - B_ID_shift);
  const int32_t leaf = handle;
  if (leaf < 0) throw runtime_error("inactive QT ID");
  handle = -1;
  if (label == 'A') {
    forget_leaf_id(leaf, point_i);
    delete_update_A(leaf, 1);
  } else if (label == 'B')
    delete_update_B(leaf, 0);
  else
    throw invalid_argument("Error: wrong label. Valid labels are 'A' or 'B'.");
}

void QuadTree::delete_update_A(int32_t node, int C) {
  while (node >= 0) {
    Node& n = nodes_[static_cast<size_t>(node)];
    const int old_matches = n.match_count;
    if (n.A_count == 1) {
      n.single_A = -1;
    } else if (n.A_count == 2) {
      bool found = false;
      for_each_child(node, [&](int32_t c) {
        if (found) return;
        const Node& ch = nodes_[static_cast<size_t>(c)];
        if (ch.A_count > 0) {
          if (ch.A_count == 1) n.single_A = ch.single_A;
          found = true;
        }
      });
    } else if (n.A_count == 0) {
      throw std::runtime_error("Node has no A-class points.");
    }
    n.A_count -= 1;
    const int32_t parent = n.parent;
    if (parent >= 0 && n.B_count == 0) {
      const double old_weight = static_cast<double>(n.A_count + 1);
      const double new_weight = static_cast<double>(n.A_count);
      sampler_remove(parent, node, old_weight);
      sampler_insert(parent, node, new_weight);
      nodes_[static_cast<size_t>(parent)].node_total_weight -= 1;
    }
    if (n.B_count > 0 && C == 1) {
      n.match_count -= 1;
      C = 0;
    }
    const double old_w = n.tree_weight;
    total_weight -= old_w;
    const double new_w = n.width * n.match_count;
    total_weight += new_w;
    touch_weight(node, old_w, new_w, old_matches);
    node = parent;
  }
}

void QuadTree::delete_update_B(int32_t node, int C) {
  const int old_matches = nodes_[node].match_count;
  nodes_[static_cast<size_t>(node)].B_count--;
  if (nodes_[static_cast<size_t>(node)].B_count == 0) {
    nodes_[static_cast<size_t>(node)].match_count = 0;
    C = nodes_[static_cast<size_t>(node)].A_count;
  } else {
    nodes_[static_cast<size_t>(node)].match_count += C;
    C = 0;
  }
  const int32_t parent = nodes_[static_cast<size_t>(node)].parent;
  if (parent >= 0) {
    if (nodes_[static_cast<size_t>(node)].A_count == 0 &&
        nodes_[static_cast<size_t>(node)].B_count == 0 && children_empty(node)) {
      unlink_child(parent, node);
    }
    delete_update_B(parent, C);
  }
  if (nodes_[static_cast<size_t>(node)].parent >= 0 &&
      nodes_[static_cast<size_t>(node)].B_count == 0 &&
      nodes_[static_cast<size_t>(node)].A_count != 0) {
    sampler_insert(nodes_[static_cast<size_t>(node)].parent, node,
                   static_cast<double>(nodes_[static_cast<size_t>(node)].A_count));
    nodes_[static_cast<size_t>(nodes_[static_cast<size_t>(node)].parent)].node_total_weight +=
        nodes_[static_cast<size_t>(node)].A_count;
  }
  const double old_weight = nodes_[static_cast<size_t>(node)].tree_weight;
  total_weight -= old_weight;
  const double new_weight =
      nodes_[static_cast<size_t>(node)].width * nodes_[static_cast<size_t>(node)].match_count;
  total_weight += new_weight;
  touch_weight(node, old_weight, new_weight, old_matches);
}
