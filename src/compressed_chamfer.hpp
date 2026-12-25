#pragma once

#include "e2lsh_hash.hpp"
#include "iid_query.hpp"
#include "paper_allocate.hpp"
#include "static_rows.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace e2lsh {

namespace child_fenwick {
inline void build(std::vector<int>& w) {
  // w[0] already holds the total, w[1..n] are eligible child weights.
  for (size_t i = 1; i < w.size(); ++i) {
    const size_t parent = i + (i & -i);
    if (parent < w.size()) w[parent] += w[i];
  }
}

inline void add(std::vector<int>& w, size_t pos, int delta) {
  w[0] += delta;
  for (size_t i = pos + 1; i < w.size(); i += i & -i) w[i] += delta;
}

inline void append(std::vector<int>& w, int weight) {
  const size_t i = w.size();
  const size_t begin = i - (i & -i);
  int sum = weight;
  for (size_t j = i - 1; j > begin; j &= j - 1) sum += w[j];
  w.push_back(sum);
  w[0] += weight;
}

inline void erase(std::vector<int>& w, size_t pos, int removed, int last) {
  w.pop_back();
  w[0] -= last;
  if (pos + 1 < w.size() && last != removed) add(w, pos, last - removed);
}
}  // namespace child_fenwick

// A real bucket at level i publishes one entry of mass
//   [occupied] * sum(A(child) : !occupied(child))
// in layer i. The root publishes all remaining mass in terminal layer L.
// Every skipped bucket is unary with the same A count and occupancy as its child.
class CompressedChamferEstimator {
  struct ExactCell {
    uint32_t id = 0;
    size_t coord_off = 0;
    Hash128 hash;
    int A_count = 0;
    int B_count = 0;
    std::vector<PointId> A_members;
  };
  struct ARecord {
    size_t coord_off = 0;
    ExactCell* cell = nullptr;
    size_t exact_pos = 0;  // back reference for swap-removal
  };

  struct Node;
  struct Link {
    Node* parent = nullptr;
    int pos = -1;
    int a = 0;
    int occupied = 0;  // #occupied direct children, or B multiplicity in an exact cell
    PointId ax = 0;
    int eligible() const { return occupied ? 0 : a; }
  };
  struct Leaf : Link {
    ExactCell* cell = nullptr;
  };

  // Both the local eligible-child index and the layer index support residual
  // rank selection. A single random integer suffices for the entire descent.
  struct Group {
    std::vector<Link*> items;
    std::vector<int> weights;  // total at 0, then flat weights or Fenwick sums
    bool wide = false;
    int total() const { return weights.empty() ? 0 : weights[0]; }

    int append(Link* x, int weight) {
      int pos = static_cast<int>(items.size());
      items.push_back(x);
      if (wide) {
        child_fenwick::append(weights, weight);
      } else {
        if (weights.empty()) weights.push_back(0);
        weights.push_back(weight);
        weights[0] += weight;
        if (items.size() == 64) {
          child_fenwick::build(weights);
          wide = true;
        }
      }
      return pos;
    }

    void change(int pos, int delta) {
      if (!delta) return;
      if (wide) child_fenwick::add(weights, pos, delta);
      else {
        weights[0] += delta;
        weights[pos + 1] += delta;
      }
    }

    // Swap-remove. The caller owns the appropriate back pointer (parent or layer).
    Link* erase(int pos, int old, int last) {
      if (wide) child_fenwick::erase(weights, pos, old, last);
      else {
        weights[0] -= old;
        weights[pos + 1] = last;
        weights.pop_back();
      }
      items[pos] = items.back();
      items.pop_back();
      return static_cast<size_t>(pos) < items.size() ? items[pos] : nullptr;
    }

    Link* select(int& rank) const {
      if (rank < 0 || rank >= total()) throw std::logic_error("compressed rank outside mass");
      size_t pos = 0;
      if (wide) {
        size_t bit = 1;
        while (bit <= items.size() / 2) bit <<= 1;
        for (; bit; bit >>= 1) {
          const size_t next = pos + bit;
          if (next <= items.size() && weights[next] <= rank) {
            pos = next;
            rank -= weights[pos];
          }
        }
      } else {
        while (rank >= weights[pos + 1]) rank -= weights[++pos];
      }
      return items[pos];
    }
  };

  // A representative H0 remains valid even when its original point expires:
  // every future member of the bucket shares this prefix at all coarser levels.
  using BranchMap = std::unordered_multimap<uint64_t, Node*>;
  // An H0 with one exact cell is itself the leaf. In that case cell is
  // non-null, occupied holds the full B multiplicity, and there is no Group.
  // Parents only observe (a, occupied != 0), so changing form is local.
  struct Node : Leaf {
    int level = 0;
    int slot = -1;
    int published = 0;
    uint64_t label = 0;
    std::vector<int64_t> h0;
    std::unique_ptr<Group> children;
    std::unique_ptr<BranchMap> branches;  // only for high fanout
  };

  Node root_;
  std::deque<Node> nodes_;
  std::vector<Node*> recycled_;
  // A cell can move between a merged node and an explicit leaf while any
  // number of A/B IDs stay live. Only this one pointer needs updating.
  std::vector<Leaf*> by_cell_{nullptr};
  std::deque<Leaf> split_leaves_;
  std::vector<Leaf*> spare_leaves_;
  std::vector<ExactCell*> b_handles_{nullptr};
  std::vector<Group> layers_;
  std::vector<std::vector<uint64_t>> offsets_;
  std::mt19937_64 geometry_;

  static constexpr double rho = 1e-4;
  const int dim_, K_;
  const size_t capacity_;
  const StaticRows borrowed_a_;
  double radius_a_ = 0, radius_b_ = 0;
  std::vector<double> anchor_, projections_, shifts_;
  std::vector<double> deltas_{rho, 2.0 * rho};
  std::vector<int64_t> h0_;
  std::mt19937_64 layer_rng_, iid_rng_;
  ExactWindow nn_window_;
  DistanceBatch batch_;
  IidQuery iid_query_;

  // Partition on the high bits; the probe sequence uses the low bits.
  std::array<FingerMap, 64> exact_map_;
  std::deque<ExactCell> exact_pool_;
  std::vector<ExactCell*> exact_by_id_{nullptr}, free_cells_;
  std::vector<float> coords_;
  std::deque<ARecord> a_pool_;
  std::vector<ARecord*> a_by_id_{nullptr}, free_a_;
  size_t a_live_ = 0;

  ARecord* aRec(PointId id) const {
    if (id >= a_by_id_.size() || !a_by_id_[id]) throw std::runtime_error("unknown A id");
    return a_by_id_[id];
  }

  void loadARow(PointId id, double* row) const {
    const size_t off = aRec(id)->coord_off;
    std::copy_n(borrowed_a_ ? borrowed_a_.at(off) : coords_.data() + off, dim_, row);
  }

  ExactCell* getOrCreateExact(const std::vector<double>& x) {
    const Hash128 h = hash128(x.data(), x.size() * sizeof(double), x.size());
    auto& map = exact_map_[h.h1 >> 58];
    const auto found = map.find(h.h1, h.h2, [&](uint32_t id) { return exact_by_id_[id]->hash.h2; });
    if (found) return exact_by_id_[found];

    ExactCell* cell;
    if (free_cells_.empty()) {
      exact_pool_.emplace_back();
      cell = &exact_pool_.back();
      cell->id = static_cast<uint32_t>(exact_by_id_.size());
      exact_by_id_.push_back(cell);
      if (!borrowed_a_) {
        cell->coord_off = coords_.size();
        coords_.resize(coords_.size() + dim_);
      }
    } else {
      cell = free_cells_.back();
      free_cells_.pop_back();
    }
    if (!borrowed_a_) std::copy(x.begin(), x.end(), coords_.begin() + cell->coord_off);
    cell->hash = h;
    map.insert(h.h1, cell->id);
    return cell;
  }

  void fillH0(const double* x) {
    for (int j = 0; j < K_; ++j) {
      const double* g = projections_.data() + static_cast<size_t>(j) * dim_;
      const double projected = simd_l2::dot(g, x, dim_);
      h0_[j] = static_cast<int64_t>(std::floor((projected + shifts_[j]) / (K_ * rho)));
    }
  }

  Node* makeNode(int level, const std::vector<int64_t>& h) {
    Node* n;
    if (recycled_.empty()) {
      nodes_.emplace_back();
      n = &nodes_.back();
    } else {
      n = recycled_.back();
      recycled_.pop_back();
    }
    n->level = level;
    if (level > 0) n->children = std::make_unique<Group>();
    n->h0 = h;
    return n;
  }

  void recycle(Node* n) {
    if (n->slot >= 0) throw std::logic_error("recycling live layer entry");
    // Retain the key buffer for a new bucket, never the old children.
    n->children = {};
    n->branches.reset();
    static_cast<Leaf&>(*n) = {};
    recycled_.push_back(n);
  }

  // Offsets implement floor((h0 + sum 2^t xi_t)/2^i). The low bits
  // of unsigned addition also work for negative h0 without signed overflow.
  int64_t prefix(int64_t h, int j, int level) const {
    const uint64_t mask = (uint64_t{1} << level) - 1;
    const uint64_t remainder = static_cast<uint64_t>(h) & mask;
    // MinGW and Clang use an arithmetic right shift for signed integers.
    return (h >> level) + static_cast<int64_t>((remainder + offsets_[level][j]) >> level);
  }

  bool same(const std::vector<int64_t>& h, const Node* n, int level) const {
    for (int j = 0; j < K_; ++j)
      if (prefix(h[j], j, level) != prefix(n->h0[j], j, level)) return false;
    return true;
  }

  // Within a randomized parent, each projection has only two children.
  // For children of the root, compare all coordinates after a matching hash.
  uint64_t edgeLabel(const Node* parent, const std::vector<int64_t>& h) const {
    const int i = parent->level - 1;
    uint64_t label = 0;
    if (parent != &root_) {
      const auto& off = offsets_[i];
      for (int j = 0; j < K_; ++j)
        label = (label << 1) | (((static_cast<uint64_t>(h[j]) + off[j]) >> i) & 1);
    } else {
      for (int j = 0; j < K_; ++j) {
        const uint64_t v = static_cast<uint64_t>(prefix(h[j], j, i));
        label ^= v + 0x9e3779b97f4a7c15ULL + (label << 6) + (label >> 2);
      }
    }
    return label;
  }

  Node* findChild(const Node* p, const std::vector<int64_t>& h, uint64_t label) const {
    const bool unique = p != &root_;
    if (p->branches) {
      auto range = p->branches->equal_range(label);
      for (auto it = range.first; it != range.second; ++it)
        if (unique || same(h, it->second, p->level - 1)) return it->second;
    } else {
      for (Link* link : p->children->items) {
        auto* n = static_cast<Node*>(link);
        if (n->label == label && (unique || same(h, n, p->level - 1))) return n;
      }
    }
    return nullptr;
  }

  // Both keys are known to agree at 'high'. Adding the shared shift
  // for that level makes the highest differing bit the exact split level.
  int commonLevel(const std::vector<int64_t>& h, const Node* child, int high) const {
    const auto& off = offsets_[high];
    uint64_t diff = 0;
    for (int j = 0; j < K_; ++j)
      diff |= (static_cast<uint64_t>(h[j]) + off[j]) ^
              (static_cast<uint64_t>(child->h0[j]) + off[j]);
    return diff ? 64 - __builtin_clzll(diff) : 0;
  }

  // Edges are replaced in place on split or collapse. The upper endpoint
  // sees the same occupancy and A count, so its weights remain unchanged.
  void replaceEdge(Node* old, Node* fresh) {
    Node* p = old->parent;
    fresh->label = old->label;
    fresh->pos = old->pos;
    fresh->parent = p;
    p->children->items[old->pos] = fresh;
    if (p->branches) {
      auto r = p->branches->equal_range(old->label);
      for (auto it = r.first; it != r.second; ++it) {
        if (it->second == old) {
          it->second = fresh;
          return;
        }
      }
      throw std::logic_error("missing compressed edge");
    }
  }

  void attach(Node* p, Node* n, uint64_t label) {
    n->parent = p;
    n->label = label;
    n->pos = p->children->append(n, n->eligible());
    if (p->branches) p->branches->emplace(label, n);
    else if (p->children->items.size() == 16) {
      p->branches = std::make_unique<BranchMap>();
      for (Link* link : p->children->items) {
        auto* child = static_cast<Node*>(link);
        p->branches->emplace(child->label, child);
      }
    }
    p->occupied += n->occupied != 0;
    p->a += n->a;
    p->ax ^= n->ax;
  }

  Node* resolve(const std::vector<int64_t>& h) {
    Node* p = &root_;
    while (p->level > 0) {
      const uint64_t label = edgeLabel(p, h);
      Node* n = findChild(p, h, label);
      if (!n) {
        // Keep the current top explicit, even when there is only one H0.
        n = makeNode(p == &root_ ? root_.level - 1 : 0, h);
        attach(p, n, label);
      } else if (n->level + 1 < p->level) {
        const int j = commonLevel(h, n, p->level - 1);
        if (j > n->level) {
          Node* fork = makeNode(j, h);
          replaceEdge(n, fork);
          attach(fork, n, edgeLabel(fork, n->h0));
          // Continue at the new fork to attach the incoming path.
          n = fork;
        }
      }
      p = n;
    }
    return p;
  }

  void publish(Node* n) {
    const int value = (n == &root_ || n->occupied) ? n->children->total() : 0;
    if (value == n->published) return;
    Group& g = layers_[n->level];
    if (!value) {
      auto* last = static_cast<Node*>(g.items.back());
      if (auto* moved = g.erase(n->slot, n->published, last->published))
        static_cast<Node*>(moved)->slot = n->slot;
      n->slot = -1;
    } else if (!n->published) {
      n->slot = g.append(n, value);
    } else {
      g.change(n->slot, value - n->published);
    }
    n->published = value;
  }

  void expand() {
    std::bernoulli_distribution coin(.5);

    const int level = root_.level - 1;
    if (level == 63) throw std::overflow_error("bucket prefix exceeds 64 bits");
    auto offset = offsets_.back();
    for (int j = 0; j < K_; ++j)
      offset[j] |= static_cast<uint64_t>(coin(geometry_)) << level;
    offsets_.push_back(std::move(offset));
    deltas_.push_back(deltas_.back() * 2);

    // The old fallback index contains only the root. Clear that entry before
    // its layer becomes a randomized layer, and regroup just the old top.
    auto old = std::move(root_.children->items);
    *root_.children = {};
    publish(&root_);
    root_.branches.reset();
    root_.a = root_.occupied = 0;
    root_.ax = 0;
    ++root_.level;
    layers_.resize(root_.level + 1);
    for (Link* link : old) {
      auto* n = static_cast<Node*>(link);
      if (n->level && n->children->items.size() == 1) {
        auto* only = static_cast<Node*>(n->children->items[0]);
        recycle(n);
        n = only;
      }
      uint64_t label = edgeLabel(&root_, n->h0);
      Node* top = findChild(&root_, n->h0, label);
      if (!top) {
        top = makeNode(root_.level - 1, n->h0);
        attach(&root_, top, label);
      }
      attach(top, n, edgeLabel(top, n->h0));
    }
    for (Link* link : root_.children->items) {
      auto* top = static_cast<Node*>(link);
      root_.children->change(top->pos, top->eligible());
      root_.a += top->a;
      root_.ax ^= top->ax;
      root_.occupied += top->occupied != 0;
      publish(top);
    }
    publish(&root_);
  }

  void includePoint(const std::vector<double>& x, bool from_a) {
    if (x.size() != static_cast<size_t>(dim_)) throw std::invalid_argument("incorrect dimension");
    if (anchor_.empty()) {
      anchor_ = x;
      return;
    }
    double& radius = from_a ? radius_a_ : radius_b_;
    radius = std::max(radius, std::sqrt(simd_l2::squared_l2(x.data(), anchor_.data(), dim_)));
  }

  void expandForRange() {
    // The radii include all points seen so far, relative to one fixed anchor.
    while (!terminalCoversRadiusSum()) expand();
  }

  Leaf* appendExact(Node* zero, ExactCell* cell, PointId ax) {
    Leaf* leaf;
    if (spare_leaves_.empty()) {
      split_leaves_.emplace_back();
      leaf = &split_leaves_.back();
    } else {
      leaf = spare_leaves_.back();
      spare_leaves_.pop_back();
    }
    leaf->cell = cell;
    leaf->a = cell->A_count;
    leaf->occupied = cell->B_count;
    leaf->ax = ax;
    leaf->parent = zero;
    leaf->pos = zero->children->append(leaf, leaf->eligible());
    by_cell_[cell->id] = leaf;
    return leaf;
  }

  Leaf* locate(const std::vector<double>& x) {
    ExactCell* cell = getOrCreateExact(x);
    if (cell->id == by_cell_.size()) by_cell_.push_back(nullptr);
    if (Leaf* live = by_cell_[cell->id]) return live;
    fillH0(x.data());
    Node* zero = resolve(h0_);
    if (!zero->children) {
      if (!zero->cell) {
        zero->cell = cell;
        by_cell_[cell->id] = zero;
        return zero;
      }
      // The second distinct cell needs a real layer-0 sampler. Keep the
      // first cell at rank zero and convert multiplicity to occupied degree.
      zero->children = std::make_unique<Group>();
      appendExact(zero, zero->cell, zero->ax);
      zero->cell = nullptr;
      zero->occupied = zero->occupied != 0;
    }
    return appendExact(zero, cell, 0);
  }

  void removeEmpty(Link* x) {
    Node* p = x->parent;
    if (p->branches) {
      auto* n = static_cast<Node*>(x);
      auto r = p->branches->equal_range(n->label);
      auto it = r.first;
      while (it != r.second && it->second != n) ++it;
      if (it == r.second) throw std::logic_error("missing empty edge");
      p->branches->erase(it);
    }
    if (auto* moved = p->children->erase(x->pos, 0, p->children->items.back()->eligible()))
      moved->pos = x->pos;
  }

  // First propagate the last A/B removal on the old topology. Empty nodes
  // now carry zero weight; a newly unary branch also has zero matched mass.
  void prune(Leaf* leaf) {
    if (leaf->a || leaf->occupied) return;
    by_cell_[leaf->cell->id] = nullptr;
    ExactCell* cell = leaf->cell;
    exact_map_[cell->hash.h1 >> 58].erase(cell->hash.h1, cell->id);
    free_cells_.push_back(cell);
    Node* n = leaf->parent;
    // Explicit exact leaves have a level-0 parent. A merged leaf IS the
    // level-0 node, including when it is a direct child of the root.
    if (n->level == 0) {
      removeEmpty(leaf);
      spare_leaves_.push_back(leaf);
      if (n->children->items.size() == 1) {
        // The last removal already unpublished layer 0. The remaining
        // cell has exactly the aggregate a and ax, and the same occupancy.
        auto* last = static_cast<Leaf*>(n->children->items.front());
        n->cell = last->cell;
        n->occupied = last->occupied;
        by_cell_[n->cell->id] = n;
        n->children.reset();
        spare_leaves_.push_back(last);
      }
      return;
    }
    n = static_cast<Node*>(leaf);
    while (n != &root_ && (!n->children || n->children->items.empty())) {
      Node* p = n->parent;
      removeEmpty(n);
      recycle(n);
      n = p;
    }
    if (n != &root_ && n->level > 0 && n->level < root_.level - 1 && n->children->items.size() == 1) {
      replaceEdge(n, static_cast<Node*>(n->children->items[0]));
      recycle(n);
    }
  }

  void changeA(Leaf* leaf, PointId id, int delta) {
    leaf->a += delta;
    leaf->cell->A_count = leaf->a;
    leaf->ax ^= id;
    Link* x = leaf;
    while (Node* p = x->parent) {
      p->a += delta;
      p->ax ^= id;
      if (!x->occupied) {
        p->children->change(x->pos, delta);
        publish(p);
      }
      x = p;
    }
  }

  void changeB(Leaf* leaf, int delta) {
    const bool before = leaf->occupied != 0;
    leaf->occupied += delta;
    leaf->cell->B_count = leaf->occupied;
    // Each iteration receives exactly one occupancy flip, not a point delta.
    // Even the first still-occupied parent must update its matched mass.
    if (before != (leaf->occupied != 0)) {
      Link* x = leaf;
      while (Node* p = x->parent) {
        const bool old = p->occupied != 0;
        p->occupied += delta;
        p->children->change(x->pos, -delta * x->a);
        publish(p);
        if (old == (p->occupied != 0)) break;
        x = p;
      }
    }
  }

  PointId addA(const std::vector<double>& x) {
    Leaf* leaf = locate(x);
    ExactCell* cell = leaf->cell;

    const PointId id = a_by_id_.size();
    ARecord* rec;
    if (free_a_.empty()) {
      a_pool_.emplace_back();
      rec = &a_pool_.back();
    } else {
      rec = free_a_.back();
      free_a_.pop_back();
    }
    // Static rows are inserted in source order, including repeated coordinates.
    rec->coord_off = borrowed_a_ ? a_live_ * static_cast<size_t>(dim_) : cell->coord_off;
    rec->cell = cell;
    rec->exact_pos = cell->A_members.size();
    cell->A_members.push_back(id);
    a_by_id_.push_back(rec);
    ++a_live_;
    changeA(leaf, id, 1);
    return id;
  }

  // Each integer rank maps to exactly one ID. Once an eligible child has
  // been selected, all descendants are B-empty, so the same index suffices.
  PointId byRank(int layer, int rank) const {
    auto* n = static_cast<Node*>(layers_[layer].select(rank));
    for (;;) {
      if (n->cell) return n->cell->A_members[rank];
      Link* child = n->children->select(rank);
      if (child->a == 1) return child->ax;
      if (n->level == 0) return static_cast<Leaf*>(child)->cell->A_members[rank];
      n = static_cast<Node*>(child);
    }
  }

  static int projectionCount(size_t n) {
    if (n == 0 || n >= static_cast<size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid set size bound");
    return static_cast<int>(std::ceil(std::log(2.0 * n)));
  }

 public:
  // Static rows are immutable and must outlive this index.
  using StaticA = StaticRows;

  CompressedChamferEstimator(int dim, size_t n, uint32_t seed, StaticA view)
      : layers_(2), geometry_(seed), dim_(dim), K_(projectionCount(n)),
        capacity_(n + 1), borrowed_a_(view), h0_(K_) {
    if (dim <= 0 || ((view.rows != nullptr) != (view.count != 0)) || view.count > n)
      throw std::invalid_argument("invalid dimension or static A view");
    // A newly inserted point can coexist with the point about to expire.
    if (!borrowed_a_) coords_.reserve(capacity_ * dim_);
    // Keep hierarchy expansion and the two samplers on independent streams.
    projections_.resize(static_cast<size_t>(K_) * dim_);
    shifts_.resize(K_);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (double& g : projections_) g = normal(geometry_);
    std::uniform_real_distribution<double> uniform(0.0, K_ * rho);
    for (double& shift : shifts_) shift = uniform(geometry_);
    std::seed_seq layer_seed{seed, 0u, 0x43505231u};
    std::seed_seq iid_seed{seed, 4u, 2027u};
    layer_rng_.seed(layer_seed);
    iid_rng_.seed(iid_seed);
    offsets_.emplace_back(K_, 0);
    root_.level = 1;
    root_.children = std::make_unique<Group>();
    if (view.rows) {
      // Update the range once per batch before placing the rows into buckets.
      constexpr size_t rows = 16384;
      std::vector<std::vector<double>> batch(std::min(rows, view.count), std::vector<double>(dim_));
      for (size_t start = 0; start < view.count; start += rows) {
        batch.resize(std::min(rows, view.count - start));
        for (size_t j = 0; j < batch.size(); ++j) {
          std::copy_n(view.at((start + j) * dim_), dim_, batch[j].begin());
          includePoint(batch[j], true);
        }
        expandForRange();
        for (const auto& row : batch) addA(row);
      }
    }
  }

  size_t sizeA() const { return a_live_; }
  size_t sizeB() const { return nn_window_.size(); }
  void reserveNNWindow(size_t rows) { nn_window_.reserve(rows, dim_); }

  bool validateStrataInvariant() const {
    size_t represented = 0, positive = 0;
    for (const auto& layer : layers_) represented += layer.total();
    for (const auto* a : a_by_id_)
      if (a && !a->cell->B_count) ++positive;
    return represented == positive;
  }

  bool terminalCoversRadiusSum() const {
    return K_ * deltas_.back() >= radius_a_ + radius_b_;
  }

  PointId insertA(const std::vector<double>& x) {
    if (borrowed_a_) throw std::logic_error("A is read-only");
    if (a_live_ >= capacity_) throw std::length_error("A exceeds capacity");
    includePoint(x, true);
    expandForRange();
    return addA(x);
  }

  void deleteA(PointId id) {
    if (borrowed_a_) throw std::logic_error("A is read-only");
    ARecord* rec = aRec(id);
    Leaf* leaf = by_cell_[rec->cell->id];
    auto& members = rec->cell->A_members;
    members[rec->exact_pos] = members.back();
    aRec(members.back())->exact_pos = rec->exact_pos;
    members.pop_back();
    changeA(leaf, id, -1);
    prune(leaf);
    a_by_id_[id] = nullptr;
    free_a_.push_back(rec);
    --a_live_;
  }

  PointId insertB(const std::vector<double>& x) {
    if (sizeB() >= capacity_) throw std::length_error("B exceeds capacity");
    includePoint(x, false);
    expandForRange();
    Leaf* leaf = locate(x);
    const PointId id = b_handles_.size();
    b_handles_.push_back(leaf->cell);
    nn_window_.insert(id, x);
    changeB(leaf, 1);
    return id;
  }

  void deleteB(PointId id) {
    if (id >= b_handles_.size() || !b_handles_[id]) throw std::runtime_error("unknown B id");
    Leaf* leaf = by_cell_[b_handles_[id]->id];
    b_handles_[id] = nullptr;
    nn_window_.erase(id);
    changeB(leaf, -1);
    prune(leaf);
  }

  double queryStratified(int budget) {
    if (!a_live_) return 0.0;
    if (nn_window_.empty()) return std::numeric_limits<double>::infinity();
    std::vector<double> masses(layers_.size());
    for (size_t i = 0; i < layers_.size(); ++i)
      masses[i] = layers_[i].total() * deltas_[i];
    const auto quotas = paperLayerAllocate(masses, budget);
    batch_.begin(budget);
    int draws = 0;
    for (size_t i = 0; i < layers_.size(); ++i) {
      const int n = layers_[i].total(), t = quotas[i];
      if (!t) continue;
      draws += std::min(n, t);
      if (t >= n) {
        for (int j = 0; j < n; ++j) batch_.add(byRank(i, j));
      } else {
        std::uniform_int_distribution<int> rank(0, n - 1);
        for (int j = 0; j < t; ++j) batch_.add(byRank(i, rank(layer_rng_)));
      }
    }
    if (!draws) return 0.0;
    batch_.compute(dim_, nn_window_.data(), sizeB(),
                   [this](PointId id, double* row) { loadARow(id, row); });

    // Sum within each layer in draw order, scaling a partial sample by N_i/T_i.
    size_t draw = 0;
    double estimate = 0;
    for (size_t i = 0; i < layers_.size(); ++i) {
      const int n = layers_[i].total(), t = std::min(n, quotas[i]);
      if (!t) continue;
      double sum = 0;
      for (int j = 0; j < t; ++j) sum += batch_.distance(draw++);
      estimate += (static_cast<double>(n) / t) * sum;
    }
    return estimate;
  }

  double queryImportance(int budget) {
    if (!a_live_) return 0.0;
    if (nn_window_.empty()) return std::numeric_limits<double>::infinity();
    std::vector<double> prefix;
    std::vector<int> active;
    double total = 0;
    for (size_t i = 0; i < layers_.size(); ++i) {
      if (!layers_[i].total()) continue;
      total += layers_[i].total() * deltas_[i];
      active.push_back(static_cast<int>(i));
      prefix.push_back(total);
    }
    if (!total) return 0.0;
    iid_query_.begin(budget);
    std::uniform_real_distribution<double> mass(0, total);
    for (int j = 0; j < budget; ++j) {
      const auto it = std::upper_bound(prefix.begin(), prefix.end(), mass(iid_rng_));
      const int i = it == prefix.end() ? active.back() : active[it - prefix.begin()];
      const int rank = std::uniform_int_distribution<int>(0, layers_[i].total() - 1)(iid_rng_);
      iid_query_.add(byRank(i, rank), total / deltas_[i]);
    }
    return iid_query_.evaluate(dim_, nn_window_.data(), sizeB(),
                               [this](PointId id, double* row) { loadARow(id, row); });
  }
};

}  // namespace e2lsh
