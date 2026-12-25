# Robustness to multiple outliers

[Table PDF](robustness.pdf) · [Table PNG](robustness.png) · [Full measurements](summary.csv) · [Reproduction commands](../../scripts/robustness/README.md)

![MARE for E2LSH4C and QT-LAYER by outlier count, distance profile and strength](robustness.png)

## Protocol

A is static. Each incoming point of B enters a FIFO window. The input order,
window sizes, query steps and sampling budgets follow the paper's static-A
experiments. Each method uses seeds 1 through 5 and sees the same outliers
and windows.

| Dataset        | Window | Query interval | Queries per seed | Budget |
| -------------- | ------:| --------------:| ----------------:| ------:|
| Text Embedding | 100    | 20             | 54               | 150    |
| Fashion-MNIST  | 500    | 166            | 57               | 200    |
| SIFT           | 500    | 166            | 57               | 300    |
| GIST           | 500    | 17             | 29               | 300    |

Let $C_t$ be the exact directed Chamfer sum for the clean set A and
window $B_t$. The reference contribution $D_0$ is the mean difference
between the original single-outlier and clean sums at matching query
times, calculated separately for each dataset.

| Group    | Extra points | Radii from the clean centroid | Target mean contribution | Source         |
| -------- | ------------:| ----------------------------- | ------------------------:| -------------- |
| clean    | 0            | —                             | 0                        | Paper, clean   |
| original | 1            | Original radius               | $D_0$                    | Paper, outlier |
| A1       | 4            | Equal                         | $D_0$                    | New            |
| A2       | 16           | Equal                         | $D_0$                    | New            |
| A3       | 64           | Equal                         | $D_0$                    | New            |
| B1       | 16           | Geometric, 16 to 1            | $0.5D_0$                 | New            |
| B2       | 16           | Geometric, 16 to 1            | $D_0$                    | New            |
| B3       | 16           | Geometric, 16 to 1            | $4D_0$                   | New            |

### Constructing and calibrating the outliers

For clean centroid $\mu$ and selected row indices $i_j$, define
$u_j=(a_{i_j}-\mu)/\lVert a_{i_j}-\mu\rVert_2$. The first direction uses row 0,
as in the original experiment. For each dataset, NumPy's `default_rng(2026)`
selects 256 candidate row IDs without replacement from the remaining rows.
In selection order, skip zero-length and duplicate directions and retain
64 directions in total. Each group uses the first $m$ directions. The data
generation seed is independent of the five algorithm seeds.

Each extra point is $o_j=\mu+r_j u_j$ in direction order, starting at
$j=0$. Equal radii use $r_j=R$. The geometric profile uses
$r_j=R\,16^{j/15}$ for $j=0,\ldots,15$. Radius refers to distance from the
centroid. The quantity controlled by calibration is the mean of the actual
nearest-neighbor contributions to B.

$$
D_t=\sum_{j=0}^{m-1}\min_{b\in B_t}\lVert o_j-b\rVert_2,
\qquad C_t^{\mathrm{aug}}=C_t+D_t.
$$

Bisection selects one $R$ per dataset and group using every scheduled
window. The resulting outliers are fixed throughout the stream. After
rounding their coordinates to float32, the script recomputes $D_t$ in float64
and checks the mean against the target with relative tolerance $10^{-6}$.
It adds $D_t$ to the [cached clean sum](../queries.csv) for each query.

### Measurements

Each new method, group, dataset and seed combination runs in a separate
single-threaded process. Runs are sequential, with E2LSH4C followed by
QT-LAYER for each seed. The original and clean controls reuse both
[estimates](../queries.csv) and [timings](../timings.csv) from the paper.

- `mare_pct` is the mean of $100|\widehat C_t-C_t^{\mathrm{aug}}|/C_t^{\mathrm{aug}}$
  over queries and the five equally weighted seeds. Lower values are better.
- `p95_pct` is the 95th percentile of the same pooled errors using linear interpolation.
- `clean_normalized_pct` uses the same absolute error divided by $C_t$, then
  averages the resulting percentages. This holds the denominator fixed across groups.
- `share_pct` averages $100D_t/C_t^{\mathrm{aug}}$ over query times.
- `query_ms` averages the five per-run ratios of total query milliseconds to
  query count. Only the estimator call is timed. Control timings were recorded
  in the earlier paper experiments.

The table reports MARE (%) to four decimal places. Bold marks the lower
error for each dataset and group. Compare Original with A1–A3 to vary
outlier count, A2 with B2 to change the radius profile, and B1–B3 to vary
strength. A strength of 1× corresponds to the original mean contribution $D_0$.

| File                         | Rows  | Contents                                                                     |
| ---------------------------- | -----:| ---------------------------------------------------------------------------- |
| [outliers.csv](outliers.csv) | 532   | Direction order, zero-based source row and radius before coordinate rounding |
| [queries.csv](queries.csv)   | 7,880 | Reference sum and both estimates by dataset, group, seed and query step      |
| [timings.csv](timings.csv)   | 320   | 240 new process measurements and 80 archived controls                        |
| [summary.csv](summary.csv)   | 64    | Error, timing and outlier contribution by dataset, group and method          |

The measurements used Windows 10 x64, Intel Core i7-11800H, 16 GB RAM, MinGW-w64
GCC 13.1.0 (`-O3 -march=native`), Python 3.12, NumPy 2.3.2 and Matplotlib 3.10.6.
