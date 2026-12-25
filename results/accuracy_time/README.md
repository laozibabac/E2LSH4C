# Accuracy vs. query time

[Vector figure](accuracy_time.pdf) · [Curve points](points.csv) · [Reproduction commands](../../scripts/accuracy_time/README.md)

![Mean absolute relative error against mean query time for E2LSH4C and QT-LAYER on four datasets](accuracy_time.png)

## Experiment protocol

A is fixed and contains one outlier. B advances by FIFO updates. Both
estimators use the paper's `out` input files, windows, query schedules and seeds
1 through 5. Each dataset uses five sampling budgets, with the paper budget
in the middle.

| Dataset | Window | Query interval | Queries per seed | Sampling budgets |
| --- | ---: | ---: | ---: | --- |
| Text Embedding | 100 | 20 | 54 | 60, 100, 150, 225, 300 |
| Fashion-MNIST | 500 | 166 | 57 | 50, 100, 200, 300, 400 |
| SIFT | 500 | 166 | 57 | 75, 150, 300, 450, 600 |
| GIST | 500 | 17 | 29 | 75, 150, 300, 450, 600 |

Each combination of dataset, budget, seed and algorithm runs in a separate
single-threaded process. The 200 processes run sequentially. For each seed,
E2LSH4C runs first and QT-LAYER second. The experiment uses the exact
distances in [the paper measurements](../queries.csv) after checking that
the five seeds agree at every scheduled query. All estimates and query
times are measured anew, including at the middle budget.

## Measurements

- **Horizontal axis.** For each run, divide the C++ query timer total in
  milliseconds by the number of queries. Average these per-query times
  equally over the five seeds. The timer covers the estimator call only.
  It excludes initialization, updates, input and output, and exact distance
  computation. The axis uses a logarithmic scale.
- **Vertical axis.** At each query compute $100\,|\hat C-C|/C$, where
  $C$ is the exact directed Chamfer distance. Average over the scheduled
  queries in each run, then average equally over seeds. Lower MARE means
  higher accuracy.
- **Curves.** Connect the five measured points in increasing budget order.
  Marker shapes and colors identify datasets. Solid lines with filled
  markers denote E2LSH4C. Dashed lines with open markers denote QT-LAYER.

| File | Rows | Contents |
| --- | ---: | --- |
| [queries.csv](queries.csv) | 4,925 | Exact distance and both estimates by dataset, budget, seed and step |
| [timings.csv](timings.csv) | 200 | Measured total query time and query count per process |
| [points.csv](points.csv) | 40 | Five-seed mean time (ms/query) and MARE (%) per plotted point |

Measurements were collected on Windows 10 x64 with an Intel Core i7-11800H,
16 GB RAM and MinGW-w64 GCC 13.1.0 (`-O3 -march=native`). Query times depend
on the host and system load.
