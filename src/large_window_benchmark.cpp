// Static A, FIFO B. Replay one index per process. Compute exact truth separately.
#include "large_window_options.hpp"
#include "compressed_chamfer.hpp"
#include "quadtree_stratified.hpp"
#include "large_window_input.hpp"

#include <iostream>
#include <memory>
#include <omp.h>
#include <numeric>

namespace {
using paper::Clock;
using paper::elapsed_ms;
using E2 = e2lsh::CompressedChamferEstimator;

void run(const large_window::Options& c) {
  const size_t window = c.window;
  paper::Matrix a(c.a);
  LargeB b(c.b);
  if (a.d != DIM || b.n <= window) throw std::invalid_argument("invalid dimensions or window");
  const size_t expected = (b.n - 1) / c.interval - (window - 1) / c.interval;
  if (!expected) throw std::invalid_argument("no scheduled query");
  std::ofstream out(c.out);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << "step,estimate,query_ms\n" << std::setprecision(17);

  // Match static-A input availability in the first-window experiments.
  volatile float touch = 0;
  for (size_t j = 0; j < a.n * a.d; j += 1024) touch = a.rows[j];
  touch = a.rows[a.n * a.d - 1];
  (void)touch;
  paper::Timing timing;
  const auto init_start = Clock::now();
  constexpr double rho = 1e-4;
  std::unique_ptr<E2> e2;
  std::unique_ptr<QuadTree> qt;
  e2lsh::ExactWindow qt_window;
  e2lsh::IidQuery qt_batch;
  std::mt19937_64 rng(c.seed);
  double excluded_ms = 0;
  if (c.mode == "e2") {
    e2 = std::make_unique<E2>(DIM, std::max(a.n, window), c.seed, E2::StaticA{a.rows, a.n});
    e2->reserveNNWindow(window + 1);
  } else {
    seed_quadtree_rng(c.seed);
    const auto scan_start = Clock::now();
    const double diameter = b.diameter(a);
    excluded_ms = elapsed_ms(scan_start);
    if (!std::isfinite(diameter) || diameter <= rho)
      throw std::runtime_error("invalid QT diameter");
    const int depth = calculate_quadtree_depth(diameter / rho);
    qt = std::make_unique<QuadTree>(DIM, 2 * diameter, depth);
    b.bind(*qt, a);
    qt->build_from_bound();
    const auto reset_start = Clock::now();
    b.clear_cache();
    excluded_ms += elapsed_ms(reset_start) + qt_spatial_scan_ms();
    for (size_t i = 0; i < a.n; ++i) qt->insert_id('A', static_cast<int>(i));
    qt_window.reserve(window + 1, DIM);
  }

  // Keep one FIFO handle per ordinary point in both methods. The NN window
  // has one extra slot because insertion always precedes expiration.
  std::vector<e2lsh::PointId> fifo(window);
  std::vector<double> row(DIM);
  auto advance = [&](size_t step) {
    b.get(step, row);
    auto& oldest = fifo[step % window];
    if (e2) {
      const auto id = e2->insertB(row);
      if (step >= window) e2->deleteB(oldest);
      oldest = id;
    } else {
      qt->insert_id('B', B_ID_shift + static_cast<int>(step));
      qt_window.insert(step, row);
      if (step >= window) {
        qt->remove_id('B', B_ID_shift + static_cast<int>(oldest));
        qt_window.erase(oldest);
      }
      oldest = step;
    }
  };
  for (size_t s = 0; s < window; ++s) advance(s);
  timing.init_ms = elapsed_ms(init_start) - excluded_ms;
  timing.update_ops = b.n - window;
  for (size_t s = window; s < b.n; ++s) {
    const auto update_start = Clock::now();
    advance(s);
    timing.update_ms_total += elapsed_ms(update_start);
    if (s % c.interval) continue;
    if (e2) {
      if (e2->sizeA() != a.n || e2->sizeB() != window || !e2->terminalCoversRadiusSum() ||
          (!timing.queries && !e2->validateStrataInvariant()))
        throw std::logic_error("invalid E2LSH4C state");
    } else if (qt->active_a_count() != static_cast<int>(a.n) || qt_window.size() != window ||
               std::accumulate(qt->layer_counts().begin(), qt->layer_counts().end(), 0) !=
                   int(a.n)) {
      throw std::logic_error("invalid QT-LAYER state");
    }
    const auto query_start = Clock::now();
    const double estimate = e2 ? e2->queryStratified(c.budget)
                               : sample_quadtree_stratified(*qt, qt_batch, rng, c.budget,
                                                            qt_window.data(), DIM, window);
    const double ms = elapsed_ms(query_start);
    if (!std::isfinite(estimate) || estimate < 0) throw std::logic_error("invalid estimate");
    out << s << ',' << estimate << ',' << ms << '\n';
    ++timing.queries;
    timing.query_ms_total += ms;
  }
  out.close();
  if (timing.queries != expected || timing.init_ms <= 0 || timing.update_ms_total <= 0 ||
      timing.query_ms_total <= 0)
    throw std::logic_error("invalid query count or timing");
  timing.save(c.timing);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    omp_set_num_threads(1);
    run(large_window::parse<true>(argc, argv));
  } catch (const std::exception& e) {
    std::cerr << "large_window_benchmark: " << e.what() << '\n';
    return 1;
  }
}
