"""Measure E2LSH4C and QT-LAYER across sampling budgets using the paper's exact values."""

import argparse
import math
from pathlib import Path
from statistics import fmean
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import CASES, DATA, EXPERIMENTS, QUERY_FIELDS, ROOT, SEEDS, schedule
from run import trial, write_csv
from tables import read_rows

BUDGETS = {
    "text": (60, 100, 150, 225, 300),
    "fashion": (50, 100, 200, 300, 400),
    "sift": (75, 150, 300, 450, 600),
    "gist": (75, 150, 300, 450, 600),
}
METHODS = ("e2", "qt")
KEY = ("ds", "case", "budget")
QUERIES = (*KEY, "seed", "step", "truth", *METHODS)
TIMINGS = (*KEY, "method", "seed", "query_ms_total", "queries")
POINTS = (*KEY, "method", "query_ms", "mare_pct")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="out")
    parser.add_argument("--datasets", nargs="+", choices=DATA)
    parser.add_argument("--budgets", nargs="+", metavar="LIST",
                        help="one comma-separated list or dataset-specific lists such as text=60,150")
    args = parser.parse_args()
    available = [ds for ds in DATA if (ds, args.case) in EXPERIMENTS]
    datasets = args.datasets or available
    if len(set(datasets)) != len(datasets) or not set(datasets) <= set(available):
        parser.error(f"choose distinct datasets for {args.case} from {', '.join(available)}")
    budgets = {ds: BUDGETS[ds] for ds in datasets}
    changed = set()
    for spec in args.budgets or ():
        name, sep, values = spec.partition("=")
        if sep:
            if name not in budgets or name in changed:
                parser.error(f"unselected or repeated dataset in --budgets: {name}")
            changed.add(name)
        elif len(args.budgets) != 1:
            parser.error("use one shared list or prefix each list with its dataset name")
        try:
            levels = tuple(int(x) for x in (values if sep else name).split(","))
        except ValueError:
            parser.error(f"invalid integer list: {spec}")
        if min(levels) < 1 or max(levels) >= 2**31 or tuple(sorted(set(levels))) != levels:
            parser.error("budgets must be strictly increasing integers from 1 to 2147483647")
        for ds in ([name] if sep else datasets):
            budgets[ds] = levels
    return args.case, budgets


def exact_values(ds, case, cache):
    steps = schedule(ds, case)[1]
    exact = {}
    for step in steps:
        values = {cache[ds, case, str(seed), str(step)]["truth"] for seed in SEEDS}
        value = next(iter(values))
        if len(values) != 1 or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"Invalid or inconsistent ground truth for {ds}/{case} at {step}")
        exact[step] = value
    return exact


def measure(tmp, ds, case, budget, exact):
    key = dict(ds=ds, case=case, budget=budget)
    queries, timings, points = [], [], []
    errors = {m: [] for m in METHODS}
    times = {m: [] for m in METHODS}
    for seed in SEEDS:
        samples = [dict(**key, seed=seed, step=s, truth=v) for s, v in exact.items()]
        for method in METHODS:
            rows, stats = trial(tmp, ds, case, method, seed, budget=budget)
            ms = stats["query_ms_total"]
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"Invalid query time for {key}, {method}, seed {seed}")
            timings.append(dict(**key, method=method, seed=seed, query_ms_total=ms,
                                queries=stats["queries"]))
            times[method].append(ms / stats["queries"])
            relative = []
            for sample, row in zip(samples, rows, strict=True):
                y, truth = float(row["estimate"]), float(sample["truth"])
                if not math.isfinite(y) or y < 0:
                    raise ValueError(f"Invalid estimate for {key}, {method}, seed {seed}")
                sample[method] = row["estimate"]
                relative.append(abs(y - truth) / truth)
            errors[method].append(100 * fmean(relative))
        queries.extend(samples)
    for method in METHODS:
        points.append(dict(**key, method=method, query_ms=fmean(times[method]),
                           mare_pct=fmean(errors[method])))
    return queries, timings, points


def main():
    case, budgets = arguments()
    cache = read_rows(ROOT / "results" / "queries.csv", QUERY_FIELDS)
    truth = {ds: exact_values(ds, case, cache) for ds in budgets}
    out = ROOT / "runs" / "accuracy_time" / case
    out.mkdir(parents=True, exist_ok=True)
    queries, timings, points = [], [], []
    total = sum(map(len, budgets.values())) * len(SEEDS) * len(METHODS)
    with TemporaryDirectory(dir=out) as work:
        for ds, levels in budgets.items():
            for budget in levels:
                print(f"{ds} {case} T={budget}", flush=True)
                q, t, p = measure(Path(work), ds, case, budget, truth[ds])
                queries.extend(q)
                timings.extend(t)
                points.extend(p)
                # Retain complete budget levels even if a later run is interrupted.
                write_csv(out / "queries.csv", QUERIES, queries)
                write_csv(out / "timings.csv", TIMINGS, timings)
                write_csv(out / "points.csv", POINTS, points)
                print(f"  {len(timings)}/{total} runs complete", flush=True)
    print(f"Saved {len(points)} points in {out}")


if __name__ == "__main__":
    main()
