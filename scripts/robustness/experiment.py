"""Compare E2LSH4C and QT-LAYER on static A with multiple outliers."""

import math
from pathlib import Path
from statistics import fmean
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import DATA, QUERY_FIELDS, ROOT, SEEDS, TIMING_FIELDS, schedule
from run import trial, write_csv
from tables import read_rows
from outliers import GROUPS, configurations

METHODS = ("e2", "qt")
FIELDS = {
    "outliers": ("ds", "group", "index", "source_row", "radius"),
    "queries": ("ds", "group", "seed", "step", "truth", *METHODS),
    "timings": ("ds", "group", "method", "seed", "query_ms_total", "queries"),
    "summary": ("ds", "group", "method", "mare_pct", "p95_pct", "clean_normalized_pct",
                "query_ms", "share_pct"),
}


def baseline(ds, case, cache, steps):
    truth = []
    for step in steps:
        values = {float(cache[ds, case, str(seed), str(step)]["truth"]) for seed in SEEDS}
        if len(values) != 1 or not 0 < next(iter(values)) < math.inf:
            raise ValueError(f"Inconsistent truth for {ds}/{case} at {step}")
        truth.append(values.pop())
    return np.array(truth)


def collect(ds, group, steps, truth, clean, extra, cache, timers, records):
    key = dict(ds=ds, group=group)
    case = "clean" if group == "clean" else "out"
    for seed in SEEDS:
        samples = [dict(**key, seed=seed, step=s, truth=float(c))
                   for s, c in zip(steps, truth, strict=True)]
        for method in METHODS:
            if extra is None:
                stats = timers[ds, case, method, str(seed)]
                estimates = [cache[ds, case, str(seed), str(s)][method] for s in steps]
            else:
                rows, stats = trial(extra.parent, ds, "clean", method, seed, extra_a=extra)
                estimates = [r["estimate"] for r in rows]
            ms = float(stats["query_ms_total"])
            if not 0 < ms < math.inf or int(stats["queries"]) != len(steps):
                raise ValueError(f"Invalid query timing for {key} {method} seed {seed}")
            records["timings"].append(dict(**key, method=method, seed=seed, query_ms_total=ms,
                                           queries=len(steps)))
            for sample, y in zip(samples, estimates, strict=True):
                if not 0 <= float(y) < math.inf:
                    raise ValueError(f"Invalid estimate for {key} {method} seed {seed}")
                sample[method] = y
        records["queries"].extend(samples)

    # Each seed has the same schedule. Pool the absolute relative errors for P95.
    block = records["queries"][-len(SEEDS) * len(steps):]
    timings = records["timings"][-len(SEEDS) * len(METHODS):]
    for method in METHODS:
        values = np.array([float(r[method]) for r in block]).reshape(len(SEEDS), len(steps))
        absolute = np.abs(values - truth)
        percent = 100 * absolute / truth
        records["summary"].append(dict(
            **key, method=method, mare_pct=percent.mean(), p95_pct=np.percentile(percent, 95),
            clean_normalized_pct=(100 * absolute / clean).mean(),
            query_ms=fmean(r["query_ms_total"] / r["queries"] for r in timings
                           if r["method"] == method),
            share_pct=(100 * (truth - clean) / truth).mean()))


def main():
    cache = read_rows(ROOT / "results/queries.csv", QUERY_FIELDS)
    timers = read_rows(ROOT / "results/timings.csv", TIMING_FIELDS)
    out = ROOT / "runs/robustness"
    out.mkdir(parents=True, exist_ok=True)
    records = {name: [] for name in FIELDS}
    count = 0
    total = len(DATA) * len(GROUPS) * len(METHODS) * len(SEEDS)
    with TemporaryDirectory(dir=out) as work:
        extra = Path(work) / "outliers.f32bin"
        for ds in DATA:
            steps = schedule(ds, "clean")[1]
            clean = baseline(ds, "clean", cache, steps)
            original = baseline(ds, "out", cache, steps)
            d0 = (original - clean).mean()
            collect(ds, "clean", steps, clean, clean, None, cache, timers, records)
            for group, indices, radii, rows, added in configurations(ds, d0):
                for j, (i, radius) in enumerate(zip(indices, radii, strict=True)):
                    records["outliers"].append(dict(ds=ds, group=group, index=j,
                                                     source_row=i, radius=radius))
                if group == "original":
                    collect(ds, group, steps, original, clean, None, cache, timers, records)
                    continue
                print(f"{ds} {group}, {len(indices)} outliers", flush=True)
                with extra.open("wb") as f:
                    f.write(struct.pack("<QQ", *rows.shape))
                    rows.tofile(f)
                collect(ds, group, steps, clean + added, clean, extra, cache, timers, records)
                for name, fields in FIELDS.items():
                    write_csv(out / f"{name}.csv", fields, records[name])
                count += len(SEEDS) * len(METHODS)
                print(f"  {count}/{total} new runs complete", flush=True)
    print(f"Saved measurements to {out}")


if __name__ == "__main__":
    main()
