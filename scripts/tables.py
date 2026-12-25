"""Validate measurements and print the paper tables without running benchmarks."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

from protocol import DATA, EXPERIMENTS, ROOT, QUERY_FIELDS, SEEDS, TIMING_FIELDS, schedule

NAMES = {"text": "Text Embedding", "fashion": "Fashion-MNIST", "sift": "SIFT", "gist": "GIST"}
SCENARIOS = {"clean": "Static A, clean", "out": "Static A, outlier",
             "dual": "Both dynamic, clean", "dual_out": "Both dynamic, outlier"}
METHODS = {"e2": "E2LSH4C", "qt": "QT-LAYER", "uniform": "Uniform",
           "brute": "Brute Force", "e2_is": "E2LSH4C-IS", "qt_is": "QuadTree"}


def read_rows(path, fields):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(fields):
            raise ValueError(f"{path}: expected {','.join(fields)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: wrong column count")
            key = tuple(row[k] for k in fields[:4])
            if key in rows:
                raise ValueError(f"{path}: duplicate record {key}")
            rows[key] = row
    return rows


def take(rows, *parts):
    key = tuple(map(str, parts))
    if key not in rows:
        raise ValueError(f"Missing record {key}")
    return rows.pop(key)


def number(row, field):
    value = float(row[field])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {field} in {row}")
    return value


def accuracy(rows, ds, case, steps):
    methods = ("e2", "qt") if case == "large" else QUERY_FIELDS[5:]
    truth = {}
    trials = []
    for seed in SEEDS:
        errors = {m: [] for m in methods}
        for step in steps:
            row = take(rows, ds, case, seed, step)
            c = number(row, "truth")
            if c == 0 or c != truth.setdefault(step, c):
                raise ValueError(f"Invalid or inconsistent truth in {row}")
            if case == "large" and any(row[m] for m in QUERY_FIELDS[7:]):
                raise ValueError(f"Unexpected large-window estimate in {row}")
            for m in methods:
                errors[m].append(abs(number(row, m) - c) / c)
        trials.append({m: 100 * fmean(errors[m]) for m in methods})
    return {m: fmean(run[m] for run in trials) for m in methods}


def performance(rows, ds, case, updates, count):
    methods = ("e2", "qt") if case == "large" else ("e2", "qt", "uniform", "brute")
    means = {}
    for m in methods:
        trials = []
        for seed in ((0,) if m == "brute" else SEEDS):
            row = take(rows, ds, case, m, seed)
            if int(row["update_ops"]) != updates or int(row["queries"]) != count:
                raise ValueError(f"Wrong number of updates or queries in {row}")
            init, peak = number(row, "init_ms"), number(row, "peak_mib")
            update = 1000 * number(row, "update_ms_total") / updates
            query = number(row, "query_ms_total") / count
            if not (init and peak and update and (query or m == "brute")):
                raise ValueError(f"Missing measurement in {row}")
            trials.append((init, peak, update, query))
        means[m] = tuple(map(fmean, zip(*trials)))
    return means


def load(directory):
    # Prefer complete CSVs and support older runs saved only by scenario.
    consolidated = (directory / "queries.csv").exists()
    if consolidated:
        queries = read_rows(directory / "queries.csv", QUERY_FIELDS)
        timings = read_rows(directory / "timings.csv", TIMING_FIELDS)
    scores, times = {}, {}
    for ds, case in EXPERIMENTS:
        if not consolidated:
            folder = directory / ds / case
            queries = read_rows(folder / "queries.csv", QUERY_FIELDS)
            timings = read_rows(folder / "timings.csv", TIMING_FIELDS)
        _, steps, updates = schedule(ds, case)
        scores[ds, case] = accuracy(queries, ds, case, steps)
        times[ds, case] = performance(timings, ds, case, updates, len(steps))
        if not consolidated and (queries or timings):
            raise ValueError(f"Unexpected records in {folder}")
    for rows in (queries, timings):
        if rows:
            raise ValueError(f"Unexpected record {next(iter(rows))}")
    return scores, times


def table(title, columns, rows):
    print(f"## {title}\n")
    for row in (columns, ["---"] * len(columns), *rows):
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def duration(x):
    digits = 6 if x < 0.001 else 5 if x < 0.01 else 4 if x < 10 else 3
    return f"{x:.{digits}f}"


def report(directory):
    scores, times = load(directory)
    inputs, errors, memory, speed, large = [], [], [], [], []
    for ds, (_, _, dim, na, nb, *_) in DATA.items():
        row = [NAMES[ds], dim, f"{na:,}", f"{nb:,}"]
        for case in ("clean", "dual"):
            params, steps, _ = schedule(ds, case)
            row.extend(f"{x:,}" for x in (*params, len(steps)))
        inputs.append(row)

    for (ds, case), values in scores.items():
        runs = times[ds, case]
        if case == "large":
            _, _, _, na, nb, _, _, (w, u, budget) = DATA[ds]
            for m, (init, peak, update, query) in runs.items():
                large.append([NAMES[ds], f"{nb+1:,}", f"{na:,}", f"{w:,}", f"{u:,}", budget,
                              METHODS[m], f"{values[m]:.4f}", f"{init:.3f}", f"{peak:.2f}",
                              f"{update:.4f}", f"{query:.3f}"])
            continue
        key = [SCENARIOS[case], NAMES[ds]]
        errors.append(key + [f"{v:.4f}" for v in values.values()])
        init, peak, update, query = zip(*runs.values())
        memory.append(key + [f"{x:.2f}" if x >= 10000 else duration(x) for x in init]
                      + [f"{x:.2f}" for x in peak])
        speed.append(key + [duration(x) for x in (*update, *query)])

    table("Table 2. Datasets and query schedules", ["Dataset", "d", "N_A", "N_B"] +
          [f"{s} {v}" for s in ("Static", "Dual") for v in ("w", "u", "T", "Q")], inputs)
    labels = ["Scenario", "Dataset"]
    names = [METHODS[m] for m in ("e2", "qt", "uniform", "brute")]
    table("Table 3. Mean absolute relative error (%)", labels + [METHODS[m] for m in QUERY_FIELDS[5:]], errors)
    table("Table 4. Initialization and peak working set", labels +
          [f"{m} {unit}" for unit in ("init (ms)", "peak (MiB)") for m in names], memory)
    table("Table 5. Update and query times", labels +
          [f"{m} {unit}" for unit in ("update (us/step)", "query (ms)") for m in names], speed)
    table("Table 6. Large active sets", ["Dataset", "Size A", "N_B", "w", "u", "T", "Method",
          "MARE (%)", "Init (ms)", "Peak (MiB)", "Update (us/step)", "Query (ms)"], large)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "results")
    report(parser.parse_args().directory)
