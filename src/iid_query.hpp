#pragma once

#include "simd_l2.hpp"
#ifdef E2LSH_LARGE_WINDOW_BATCH
#include "large_window_nn.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace e2lsh {

using PointId = uint64_t;

// Swap-remove expired points to keep B contiguous for exact NN scans.
class ExactWindow {
 public:
  void reserve(size_t rows, size_t dim) {
    if (!dim || (dim_ && dim_ != dim)) throw std::invalid_argument("invalid window dimension");
    if (rows > rows_.max_size() / dim) throw std::length_error("window too large");
    rows_.reserve(rows * dim);
    ids_.reserve(rows);
    positions_.reserve(rows);
    dim_ = dim;
  }

  void insert(PointId id, const std::vector<double>& row) {
    if (row.empty() || (dim_ && row.size() != dim_)) throw std::invalid_argument("invalid window row");
    dim_ = row.size();
    if (!positions_.emplace(id, ids_.size()).second) throw std::logic_error("duplicate window id");
    ids_.push_back(id);
    rows_.insert(rows_.end(), row.begin(), row.end());
  }
  void erase(PointId id) {
    const auto found = positions_.find(id);
    if (found == positions_.end()) throw std::logic_error("unknown window id");
    const size_t pos = found->second, last = ids_.size() - 1;
    if (pos != last) {
      std::copy_n(rows_.data() + last * dim_, dim_, rows_.data() + pos * dim_);
      ids_[pos] = ids_.back();
      positions_.at(ids_[pos]) = pos;
    }
    positions_.erase(found);
    ids_.pop_back();
    rows_.resize(last * dim_);
  }
  size_t size() const { return ids_.size(); }
  bool empty() const { return ids_.empty(); }
  const double* data() const { return rows_.data(); }

 private:
  size_t dim_ = 0;
  std::unordered_map<PointId, size_t> positions_;
  std::vector<PointId> ids_;
  std::vector<double, AlignedAlloc<double>> rows_;
};

// Cache a single exact distance per distinct sampled point. Keep the original
// draw order (including repeats) for the final floating-point reduction.
class DistanceBatch {
 public:
  void begin(int budget) {
    if (budget < 1) throw std::invalid_argument("invalid query budget");
    ids_.clear();
    draws_.clear();
    ids_.reserve(budget);
    draws_.reserve(budget);
    size_t capacity = 2;
    while (capacity < 2 * static_cast<size_t>(budget)) capacity *= 2;
    slots_.assign(capacity, -1);
  }

  void add(PointId id) {
    size_t slot = static_cast<size_t>(id) & (slots_.size() - 1);
    while (slots_[slot] >= 0 && ids_[slots_[slot]] != id) slot = (slot + 1) & (slots_.size() - 1);
    if (slots_[slot] < 0) {
      slots_[slot] = static_cast<int>(ids_.size());
      ids_.push_back(id);
    }
    draws_.push_back(slots_[slot]);
  }

  template <typename FillRow>
  void compute(int dim, const double* window, size_t size, FillRow fill) {
    if (!size || !window) throw std::runtime_error("empty query window");
    const size_t stride = static_cast<size_t>(dim);
    // Offset the two sets by 128 bytes to reduce cache-set conflicts.
    packed_.resize(ids_.size() * stride + 32);
    const auto offset = ((reinterpret_cast<uintptr_t>(window) -
                          reinterpret_cast<uintptr_t>(packed_.data()) + 128) & 255) / sizeof(double);
    double* rows = packed_.data() + offset;
    distances_.resize(ids_.size());
    for (size_t index = 0; index < ids_.size(); ++index)
      fill(ids_[index], rows + index * stride);
#ifdef E2LSH_LARGE_WINDOW_BATCH
    simd_l2::large_batch_nn(rows, ids_.size(), dim, window, size, distances_.data());
#else
    for (size_t index = 0; index < ids_.size(); ++index)
      distances_[index] = simd_l2::min_l2_flat(rows + index * stride, dim, window, size);
#endif
  }

  double distance(size_t draw) const { return distances_[draws_[draw]]; }

 private:
  std::vector<int> slots_, draws_;
  std::vector<PointId> ids_;
  std::vector<double> distances_;
  std::vector<double, AlignedAlloc<double>> packed_;
};

class IidQuery {
 public:
  void begin(int budget) {
    batch_.begin(budget);
    budget_ = static_cast<size_t>(budget);
    weights_.clear();
    weights_.reserve(budget_);
  }

  void add(PointId id, double inverse_probability) {
    if (!(inverse_probability > 0) || !std::isfinite(inverse_probability) || weights_.size() >= budget_)
      throw std::runtime_error("invalid draw");
    batch_.add(id);
    weights_.push_back(inverse_probability);
  }

  template <class FillRow>
  double evaluate(int dim, const double* window, size_t size, FillRow fill) {
    if (weights_.size() != budget_) throw std::runtime_error("incomplete query");
    batch_.compute(dim, window, size, fill);
    double sum = 0;
    for (size_t i = 0; i < weights_.size(); ++i)
      sum += batch_.distance(i) * weights_[i];
    return sum / static_cast<double>(budget_);
  }

 private:
  DistanceBatch batch_;
  std::vector<double> weights_;
  size_t budget_ = 0;
};

}  // namespace e2lsh
