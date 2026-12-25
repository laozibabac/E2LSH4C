"""Dataset sizes and query schedules from Tables 2 and 6."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ("clean", "out", "dual", "dual_out", "large")
# Directory, A filename stem, dimension, source sizes, then (window, interval,
# budget) for static A, two dynamic sets, and swapped inputs with static A.
DATA = {
    "text": ("TextEmbedding", "base", 300, 1880, 1178,
             (100, 20, 150), (1500, 20, 100), None),
    "fashion": ("Fashion-MNIST", "train", 784, 60000, 10000,
                (500, 166, 200), (3500, 1166, 100), (54000, 100, 200)),
    "sift": ("SIFT", "base", 128, 1000000, 10000,
             (500, 166, 300), (50000, 16666, 500), (900000, 1667, 200)),
    "gist": ("GIST_1M", "base", 960, 1000000, 1000,
             (500, 17, 300), (50000, 16666, 500), (400000, 10000, 100)),
}

# Match the row order of the archived measurements.
EXPERIMENTS = tuple((ds, case) for case in CASES for ds in DATA
                    if case != "large" or DATA[ds][-1] is not None)

QUERY_FIELDS = ("ds", "case", "seed", "step", "truth", "e2", "qt", "uniform", "e2_is", "qt_is")
TIMING_FIELDS = ("ds", "case", "method", "seed", "init_ms", "peak_mib",
                 "update_ms_total", "update_ops", "query_ms_total", "queries")

SEEDS = range(1, 6)


def schedule(ds, case):
    _, _, _, na, nb, static, dual, large = DATA[ds]
    if case == "large":
        (w, u, budget), length = large, na
    elif case in ("dual", "dual_out"):
        (w, u, budget), length = dual, na + nb
    else:
        (w, u, budget), length = static, nb
    # Zero-based step w is the first insertion with an expiration.
    steps = range((w + u - 1) // u * u, length, u)
    return (w, u, budget), steps, length - w
