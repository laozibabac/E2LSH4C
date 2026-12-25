// Run one hierarchy per process. Only the accuracy runs also draw IID samples.
#include "paper_inputs.hpp"
#include "compressed_chamfer.hpp"
#include "quadtree_compare.hpp"
#include "quadtree_stratified.hpp"

#include <omp.h>
#include <deque>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>

namespace {
using namespace paper;
using Index = e2lsh::CompressedChamferEstimator;

struct Event {
  bool is_a;
  size_t source_id;
  e2lsh::PointId point_id = 0;
};

void run(const Options& o) {
  if (o.mode != "e2" && o.mode != "qt") throw std::invalid_argument("expected --mode e2 or qt");
  const Matrix a(o.dir + "/" + o.a_name);
  const Matrix source(o.dir + "/query.f32bin");
  if (a.d != DIM || source.d != DIM)
    throw std::runtime_error("source and benchmark dimensions differ");
  std::optional<Matrix> extra;
  StaticRows points{a.rows, a.n};
  if (!o.extra_a.empty()) {
    extra.emplace(o.extra_a);
    if (extra->d != DIM || extra->n > 64)
      throw std::invalid_argument("expected 1 to 64 outliers of the input dimension");
    for (size_t j = 0; j < extra->n * DIM; ++j)
      if (!std::isfinite(extra->rows[j])) throw std::invalid_argument("nonfinite outlier");
    points = {a.rows, a.n + extra->n, extra->rows, a.n * DIM};
  }
  const size_t streaming_a = points.count - size_t(o.pin_outlier);
  const size_t steps = source.n + (o.dual ? streaming_a : 0);
  if (!streaming_a || o.window >= steps)
    throw std::runtime_error("input too small for the scheduled window");
  std::vector<std::vector<double>> b(source.n, std::vector<double>(DIM));
  for (size_t i = 0; i < b.size(); ++i) source.get(i, b[i]);
  std::ofstream out(o.out);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << (o.paired_sampling ? "step,estimate,iid\n" : "step,estimate\n") << std::setprecision(17);

  // Bring only the A pages needed for the first window into memory.
  const size_t prefix_a =
      o.dual ? o.window - ((o.window + 1) * b.size() - 1) / (streaming_a + b.size()) : points.count;
  if (!prefix_a) throw std::runtime_error("no A points in the first window");
  volatile float touch = 0;
  for (size_t j = 0; j < prefix_a * DIM; j += 1024) touch = *points.at(j);
  touch = *points.at(prefix_a * DIM - 1);
  if (o.pin_outlier) touch = a.row(streaming_a)[0];
  (void)touch;

  Timing timing;
  const auto init_start = Clock::now();
  std::unique_ptr<Index> e2;
  std::unique_ptr<QuadTree> qt;
  e2lsh::ExactWindow qt_window;
  e2lsh::IidQuery qt_batch;
  std::mt19937_64 layer_rng(o.seed);
  double scans_ms = 0;
  if (o.mode == "e2") {
    const size_t n = o.dual ? o.window + size_t(o.pin_outlier) : std::max(points.count, o.window);
    const Index::StaticA view = o.dual ? Index::StaticA{} : points;
    e2 = std::make_unique<Index>(DIM, n, o.seed, view);
  } else {
    seed_quadtree_rng(o.seed);
    const auto scan = Clock::now();
    const double diameter = diameter_2approx_flat(points, b);
    scans_ms = elapsed_ms(scan);
    if (!std::isfinite(diameter) || diameter <= 1e-4)
      throw std::runtime_error("invalid QuadTree diameter");
    const int depth = calculate_quadtree_depth(diameter / 1e-4);
    qt = std::make_unique<QuadTree>(DIM, 2 * diameter, depth);
    if (o.paired_sampling) qt->enable_iid();
    CoordAccess coords;
    coords.A = points;
    coords.Bn = &b;
    coords.nB = static_cast<int>(b.size());
    coords.dim = DIM;
    qt->bind(coords);
    qt->build_from_bound();
    scans_ms += qt_spatial_scan_ms();
    if (!o.dual)
      for (int i = 0; i < static_cast<int>(points.count); ++i) qt->insert_id('A', i);
  }

  // With both sets dynamic, the persistent outlier never enters the FIFO.
  std::vector<double> row(DIM);
  if (o.pin_outlier) {
    if (e2) {
      a.get(streaming_a, row);
      e2->insertA(row);
    } else {
      qt->insert_id('A', static_cast<int>(streaming_a));
    }
  }
  std::deque<Event> stream;
  size_t na = o.dual ? size_t(o.pin_outlier) : points.count, nb = 0;
  size_t ai = 0, bi = 0;
  for (size_t step = 0; step < steps; ++step) {
    const bool is_a = take_a(o.dual, ai, bi, streaming_a, b.size());
    const size_t id = is_a ? ai++ : bi++;
    stream.push_back({is_a, id});
    const bool expire = stream.size() > o.window;
    const Event old = stream.front();
    if (expire) stream.pop_front();
    const auto update_start = expire ? Clock::now() : Clock::time_point{};
    if (e2) {
      if (is_a) {
        a.get(id, row);
        stream.back().point_id = e2->insertA(row);
      } else {
        stream.back().point_id = e2->insertB(b[id]);
      }
      if (expire) {
        if (old.is_a)
          e2->deleteA(old.point_id);
        else
          e2->deleteB(old.point_id);
      }
    } else {
      if (is_a) {
        qt->insert_id('A', static_cast<int>(id));
      } else {
        qt->insert_id('B', B_ID_shift + static_cast<int>(id));
        qt_window.insert(id, b[id]);
      }
      if (expire) {
        if (old.is_a) {
          qt->remove_id('A', static_cast<int>(old.source_id));
        } else {
          qt->remove_id('B', B_ID_shift + static_cast<int>(old.source_id));
          qt_window.erase(old.source_id);
        }
      }
    }
    if (expire) {
      timing.update_ms_total += elapsed_ms(update_start);
      ++timing.update_ops;
    }
    ++(is_a ? na : nb);
    if (expire) --(old.is_a ? na : nb);
    if (step + 1 == o.window) {
      timing.init_ms = elapsed_ms(init_start) - scans_ms;
      if (na != prefix_a + size_t(o.pin_outlier) || !nb)
        throw std::logic_error("invalid initial window");
    }
    if (step < o.window || step % o.interval || !na || !nb) continue;

    if (e2) {
      if (e2->sizeA() != na || e2->sizeB() != nb || !e2->terminalCoversRadiusSum() ||
          (!timing.queries && !e2->validateStrataInvariant()))
        throw std::logic_error("invalid E2LSH4C state");
    } else if (qt->active_a_count() != static_cast<int>(na) || qt_window.size() != nb ||
               std::accumulate(qt->layer_counts().begin(), qt->layer_counts().end(), 0) !=
                   int(na)) {
      throw std::logic_error("invalid QT-LAYER state");
    }

    const auto query_start = Clock::now();
    const double estimate = e2 ? e2->queryStratified(o.budget)
                               : sample_quadtree_stratified(*qt, qt_batch, layer_rng, o.budget,
                                                            qt_window.data(), DIM, nb);
    timing.query_ms_total += elapsed_ms(query_start);
    if (!std::isfinite(estimate) || estimate < 0) throw std::logic_error("invalid layer estimate");
    out << step << ',' << estimate;
    if (o.paired_sampling) {
      const double iid =
          e2 ? e2->queryImportance(o.budget)
             : sample_quadtree_flat(*qt, qt_batch, o.budget, qt_window.data(), DIM, nb);
      if (!std::isfinite(iid) || iid < 0) throw std::logic_error("invalid IID estimate");
      out << ',' << iid;
    }
    out << '\n';
    ++timing.queries;
  }
  out.close();
  if (!timing.queries || timing.init_ms <= 0) throw std::logic_error("incomplete run");
  timing.save(o.timing);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    omp_set_num_threads(1);
    run(paper::parse(argc, argv));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "benchmark: " << e.what() << '\n';
    return 1;
  }
}
