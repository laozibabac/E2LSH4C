// Brute Force supplies exact snapshots. Uniform draws A with replacement.
#include "fast_dynamic_chamfer.hpp"
#include "iid_query.hpp"
#include "paper_inputs.hpp"
#include "static_chamfer.hpp"

#include <deque>
#include <iostream>
#include <omp.h>
#include <optional>
#include <random>

namespace {
using namespace paper;

struct Uniform {
  std::mt19937 rng;
  std::deque<size_t> ids;
  e2lsh::ExactWindow b;

  explicit Uniform(unsigned seed) : rng(seed) {}

  double query(const Matrix& a, const Options& o) {
    const size_t count = o.dual ? ids.size() : a.n;
    std::uniform_int_distribution<size_t> pick(0, count - 1);
    std::vector<double> point(a.d);
    double sum = 0;
    for (int j = 0; j < o.budget; ++j) {
      const size_t rank = pick(rng);
      a.get(o.dual ? ids[rank] : rank, point);
      sum += e2lsh::simd_l2::min_l2_flat(point.data(), static_cast<int>(a.d), b.data(), b.size());
    }
    return sum * static_cast<double>(count) / o.budget;
  }
};

void stream(const Options& o, std::ostream& out, Timing& times) {
  const Matrix a(o.dir + "/" + o.a_name);
  const Matrix source(o.dir + "/query.f32bin");
  if (a.d != source.d) throw std::runtime_error("A and B dimensions differ");
  // Decode the B source before timing any updates.
  std::vector<std::vector<double>> b(source.n, std::vector<double>(source.d));
  for (size_t i = 0; i < b.size(); ++i) source.get(i, b[i]);
  const bool exact = o.mode == "exact";
  std::optional<FastDynamicChamfer> dc;
  std::optional<Uniform> uniform;
  std::vector<double> row(a.d);
  const size_t ordinary = a.n - size_t(o.pin_outlier);
  const auto init_start = Clock::now();
  if (exact) dc.emplace(a.d);
  else uniform.emplace(o.seed);
  if (exact && o.pin_outlier) {
    a.get(ordinary, row);
    dc->insert_A(row);
  }
  if (!exact && o.pin_outlier) uniform->ids.push_back(ordinary);
  struct Event { bool is_a; size_t id; };
  std::deque<Event> stream;
  const size_t steps = b.size() + (o.dual ? ordinary : 0);
  size_t ai = 0, bi = 0;
  for (size_t step = 0; step < steps; ++step) {
    const bool is_a = take_a(o.dual, ai, bi, ordinary, b.size());
    const size_t id = is_a ? ai++ : bi++;
    stream.push_back({is_a, id});
    const bool expire = stream.size() > o.window;
    const auto old = stream.front();
    if (expire) stream.pop_front();
    const auto update_start = expire ? Clock::now() : Clock::time_point{};
    if (exact) {
      if (is_a) {
        a.get(id, row);
        dc->insert_A(row);
      } else dc->insert_B(b[id]);
      if (expire) {
        // A pinned row occupies position 0 and never enters the FIFO.
        if (old.is_a) dc->delete_A(size_t(o.pin_outlier));
        else dc->delete_B(0);
      }
    } else {
      if (is_a) uniform->ids.push_back(id);
      else uniform->b.insert(id, b[id]);
      if (expire) {
        if (old.is_a) uniform->ids.erase(uniform->ids.begin() + int(o.pin_outlier));
        else uniform->b.erase(old.id);
      }
    }
    if (expire) {
      times.update_ms_total += elapsed_ms(update_start);
      ++times.update_ops;
    }
    if (step + 1 == o.window) times.init_ms = elapsed_ms(init_start);
    if (step < o.window || step % o.interval) continue;

    const auto query = Clock::now();
    const double value = exact ? dc->current() : uniform->query(a, o);
    times.query_ms_total += elapsed_ms(query);
    out << step << ',' << value << '\n';
    ++times.queries;
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    omp_set_num_threads(1);
    const auto o = paper::parse(argc, argv);
    if (o.mode != "uniform" && o.mode != "exact")
      throw std::invalid_argument("expected uniform or exact");
    std::ofstream out(o.out);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << (o.mode == "exact" ? "step,chamfer\n" : "step,estimate\n");
    paper::Timing times;
    if (!o.dual && o.mode == "exact") paper::static_exact(o, out, times);
    else stream(o, out, times);
    out.close();
    if (!times.queries) throw std::runtime_error("no queries scheduled");
    times.save(o.timing);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "reference: " << e.what() << '\n';
    return 1;
  }
}
