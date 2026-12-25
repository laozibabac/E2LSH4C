#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace e2lsh {

// Reserve one draw for each nonempty layer. Apportion the rest by
// largest remainder, breaking exact ties in increasing layer order.
inline std::vector<int> paperLayerAllocate(const std::vector<double>& weights, int budget) {
  std::vector<int> quotas(weights.size(), 0);
  std::vector<std::pair<long double, size_t>> remainders;
  long double total = 0;
  for (size_t i = 0; i < weights.size(); ++i) {
    if (!std::isfinite(weights[i]) || weights[i] < 0)
      throw std::invalid_argument("invalid layer mass");
    if (weights[i] == 0) continue;
    total += weights[i];
    remainders.emplace_back(0, i);
  }
  if (remainders.empty()) return quotas;
  const int s = static_cast<int>(remainders.size());
  if (budget <= s) throw std::invalid_argument("paper allocation requires T > nonempty layer count");
  const int free_draws = budget - s;
  int remaining = free_draws;
  for (auto& [fraction, i] : remainders) {
    const long double ideal = (static_cast<long double>(weights[i]) / total) * free_draws;
    const int base = static_cast<int>(std::floor(ideal));
    quotas[i] = 1 + base;
    fraction = ideal - base;
    remaining -= base;
  }
  if (remaining < 0 || remaining > s) throw std::logic_error("invalid layer rounding residual");
  std::sort(remainders.begin(), remainders.end(), [](const auto& a, const auto& b) {
    return a.first == b.first ? a.second < b.second : a.first > b.first;
  });
  for (int k = 0; k < remaining; ++k) ++quotas[remainders[k].second];
  return quotas;
}

}  // namespace e2lsh
