"""Run all experiments, or a single dataset and optional scenario."""

import argparse
import csv
import ctypes
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from protocol import CASES, DATA, EXPERIMENTS, QUERY_FIELDS, ROOT, SEEDS, TIMING_FIELDS, schedule
from tables import load, read_rows


class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("page_faults", ctypes.c_uint32),
                ("peak_working_set", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]


def execute(cmd):
    # The process handle retains the Windows peak after exit, including short runs.
    get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_uint32]
    get_memory.restype = ctypes.c_int
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE")
    with subprocess.Popen(list(map(str, cmd)), cwd=ROOT, env=env) as process:
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, process.args)
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not get_memory(int(process._handle), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak_working_set / 2**20


def command(ds, case, method, seed, *, budget=None):
    folder, stem, dim, *_ = DATA[ds]
    (w, interval, default_budget), _, _ = schedule(ds, case)
    data = Path("data") / folder
    if case == "large":
        exe = "large_truth" if method == "brute" else f"large_{dim}"
        args = ["--a", data / "query_with_outlier.f32bin", "--b", data / f"{stem}.f32bin",
                "--window", w, "--interval", interval]
        if method != "brute":
            args += ["--mode", method]
    else:
        exe = "reference" if method in ("brute", "uniform") else f"benchmark_{dim}"
        a = stem + ("_with_outlier" if case.endswith("out") else "") + ".f32bin"
        args = ["--data-dir", data, "--a-name", a, "--window-size", w,
                "--query-interval", interval, "--mode", "exact" if method == "brute" else method]
        if case.startswith("dual"):
            args.append("--dual-dynamic")
    if method != "brute":
        args += ["--T", default_budget if budget is None else budget, "--seed", seed]
    return [ROOT / "build" / (exe + ".exe"), *args]


def trial(tmp, ds, case, method, seed, paired=False, *, budget=None, extra_a=None):
    """Read a single process's snapshots before the next trial starts."""
    args = command(ds, case, method, seed, budget=budget)
    if extra_a is not None:
        args += ["--extra-a", extra_a.relative_to(ROOT)]
    if paired:
        args.append("--paired-sampling")
    timed = (case, method) != ("large", "brute")
    raw, stats = tmp / "values.csv", tmp / "timing.json"
    if timed:
        args += ["--timing-out", stats.relative_to(ROOT)]
    peak = execute([*args, "--out", raw.relative_to(ROOT)])
    with raw.open(newline="") as f:
        rows = list(csv.DictReader(f))
    raw.unlink()
    _, steps, ops = schedule(ds, case)
    if [int(r["step"]) for r in rows] != list(steps):
        raise ValueError(f"Wrong query steps for {args}")
    measurements = None
    if timed:
        stats_row = json.loads(stats.read_bytes())
        stats.unlink()
        if stats_row["update_ops"] != ops or stats_row["queries"] != len(steps):
            raise ValueError(f"Wrong update or query count for {args}")
        measurements = dict(ds=ds, case=case, method=method, seed=seed, peak_mib=peak, **stats_row)
    return rows, measurements


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def scenario(ds, case):
    directory = ROOT / "runs" / ds / case
    directory.mkdir(parents=True, exist_ok=True)
    queries, timings = [], []
    large = case == "large"
    methods = ("e2", "qt") if large else ("e2", "qt", "uniform")
    with TemporaryDirectory(dir=directory) as work:
        tmp = Path(work)
        print(ds, case, "ground truth", flush=True)
        truth, brute = trial(tmp, ds, case, "brute", 0)
        if brute:
            timings.append(brute)
        for seed in SEEDS:
            snapshots = [dict(ds=ds, case=case, seed=seed, step=row["step"], truth=row["chamfer"])
                         for row in truth]
            for method in methods:
                print(ds, case, seed, method, flush=True)
                rows, times = trial(tmp, ds, case, method, seed)
                timings.append(times)
                for sample, row in zip(snapshots, rows, strict=True):
                    sample[method] = row["estimate"]

                # Table 3 pairs both sampling rules on the same hierarchy.
                # The timing process above runs the layer sampler alone.
                if not large and method in ("e2", "qt"):
                    paired, _ = trial(tmp, ds, case, method, seed, paired=True)
                    for sample, row in zip(snapshots, paired, strict=True):
                        if float(sample[method]) != float(row["estimate"]):
                            raise ValueError(f"Layer estimate changed in paired run at {row['step']}")
                        sample[method + "_is"] = row["iid"]
            queries.extend(snapshots)
    values = ("truth", *methods) if large else QUERY_FIELDS[4:]
    for sample in queries:
        for field in values:
            value = float(sample[field])
            if not math.isfinite(value) or value < 0 or (field == "truth" and not value):
                raise ValueError(f"Invalid {field} at {sample['step']}")
    write_csv(directory / "queries.csv", QUERY_FIELDS, queries)
    write_csv(directory / "timings.csv", TIMING_FIELDS, timings)


def consolidate():
    runs = ROOT / "runs"
    folders = [runs / ds / case for ds, case in EXPERIMENTS]
    outputs = (("queries.csv", QUERY_FIELDS), ("timings.csv", TIMING_FIELDS))
    if not all((folder / name).is_file() for folder in folders for name, _ in outputs):
        return

    # Validate both files together before replacing the previous complete run.
    with TemporaryDirectory(dir=runs) as work:
        stage = Path(work)
        for name, fields in outputs:
            rows = (row for folder in folders for row in read_rows(folder / name, fields).values())
            write_csv(stage / name, fields, rows)
        load(stage)
        for name, _ in outputs:
            (stage / name).replace(runs / name)
    print("Saved runs/queries.csv and runs/timings.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=DATA)
    parser.add_argument("case", nargs="?", choices=CASES)
    args = parser.parse_args()
    if args.case and (args.dataset, args.case) not in EXPERIMENTS:
        parser.error("Table 6 contains fashion, sift and gist")
    for ds in ([args.dataset] if args.dataset else DATA):
        for case in ([args.case] if args.case else CASES):
            if (ds, case) in EXPERIMENTS:
                scenario(ds, case)
    consolidate()


if __name__ == "__main__":
    main()
