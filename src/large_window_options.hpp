#pragma once

#include "cli.hpp"

namespace large_window {

struct Options {
  std::string a, b, out, mode, timing;
  int window = 0, interval = 0, seed = 0, budget = 0;
};

template <bool Benchmark>
Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (++i == argc) throw std::invalid_argument("missing value for " + key);
    const std::string value = argv[i];
    if (key == "--a")
      o.a = value;
    else if (key == "--b")
      o.b = value;
    else if (key == "--out")
      o.out = value;
    else if (key == "--window")
      o.window = cli::positive(key, value);
    else if (key == "--interval")
      o.interval = cli::positive(key, value);
    else if (Benchmark && key == "--mode")
      o.mode = value;
    else if (Benchmark && key == "--seed")
      o.seed = cli::positive(key, value);
    else if (Benchmark && key == "--T")
      o.budget = cli::positive(key, value);
    else if (Benchmark && key == "--timing-out")
      o.timing = value;
    else
      throw std::invalid_argument("unexpected option " + key);
  }
  if (o.a.empty() || o.b.empty() || o.out.empty() || !o.window || !o.interval ||
      cli::same_file(o.out, o.a) || cli::same_file(o.out, o.b))
    throw std::invalid_argument("expected --a --b --window --interval and a distinct --out");
  if constexpr (Benchmark) {
    if ((o.mode != "e2" && o.mode != "qt") || !o.seed || o.seed > 5 || !o.budget ||
        o.timing.empty() || cli::same_file(o.timing, o.out) || cli::same_file(o.timing, o.a) ||
        cli::same_file(o.timing, o.b))
      throw std::invalid_argument(
          "expected --mode e2|qt --seed 1..5 --T and a distinct --timing-out");
  }
  return o;
}

}  // namespace large_window
