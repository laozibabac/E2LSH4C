"""Plot the measured query time and MARE of both methods on one set of axes."""

import argparse
import csv
import math
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter, StrMethodFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import EXPERIMENTS, ROOT
from tables import METHODS, NAMES

# Dataset identity is preserved in grayscale by the marker shape.
STYLES = {
    "text": ("o", "#185bad", "#4083cd"),
    "fashion": ("s", "#00745e", "#129a80"),
    "sift": ("D", "#bf4b0b", "#e57722"),
    "gist": ("^", "#833e98", "#af63b4"),
}


def read_points(path):
    series, cases = {}, set()
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ds, case, method = row["ds"], row["case"], row["method"]
            budget = int(row["budget"])
            x, y = float(row["query_ms"]), float(row["mare_pct"])
            if (ds, case) not in EXPERIMENTS or method not in ("e2", "qt"):
                raise ValueError(f"Unknown experiment in {row}")
            cases.add(case)
            points = series.setdefault(ds, {"e2": {}, "qt": {}})[method]
            if budget <= 0 or budget in points or not (0 < x < math.inf and 0 <= y < math.inf):
                raise ValueError(f"Invalid or duplicate point in {row}")
            points[budget] = (x, y)
    if len(cases) != 1 or any(v["e2"].keys() != v["qt"].keys() for v in series.values()):
        raise ValueError("Expected one scenario with both methods at each budget")
    return series


def draw(directory):
    series = read_points(directory / "points.csv")
    ink, rule = "#1b2838", "#d9e0e7"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    fig.subplots_adjust(left=.102, right=.982, bottom=.15, top=.86)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(which="major", color=rule, linewidth=.65)
    ax.tick_params(which="both", length=0, pad=6)
    ax.set_xscale("log")
    ax.set_xlabel("Mean query time (ms/query)", fontsize=11, labelpad=8)
    ax.set_ylabel("Mean absolute relative error (%)", fontsize=11, labelpad=9)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 4, 5, 10]))

    datasets = []
    for ds, (shape, dark, light) in STYLES.items():
        if ds not in series:
            continue
        datasets.append(Line2D([], [], label=NAMES[ds], marker=shape, markersize=6,
                               color=dark, linestyle="none"))
        for method in ("qt", "e2"):
            # Connect the measured points in budget order, without smoothing or jitter.
            points = series[ds][method]
            x, y = zip(*(points[t] for t in sorted(points)))
            solid = method == "e2"
            color = dark if solid else light
            ax.plot(x, y, color=color, lw=1.65, ls="-" if solid else (0, (3, 2)),
                    zorder=2 if solid else 3)
            # Draw all markers above intersecting lines. The larger open marker
            # remains visible around the filled one at nearly coincident points.
            ax.plot(x, y, ls="none", marker=shape, ms=5.8 if solid else 7,
                    mfc=color if solid else "white", mec="white" if solid else color,
                    mew=.75 if solid else 1.4, zorder=5 if solid else 4)
    ax.margins(x=.04, y=.08)
    lo, hi = ax.get_xlim()
    if hi / lo >= 8:
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=15))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))

    methods = [Line2D([], [], color=ink, lw=1.65, ls=ls, marker="o", ms=5.5,
                      mfc=face, label=METHODS[m])
               for m, ls, face in (("e2", "-", ink), ("qt", (0, (3, 2)), "white"))]
    fig.legend(handles=datasets, loc="upper left", bbox_to_anchor=(.09, .977),
               frameon=False, ncols=len(datasets), handlelength=1, handletextpad=.4,
               columnspacing=1.25, fontsize=9.5)
    fig.legend(handles=methods, loc="upper right", bbox_to_anchor=(.99, .977),
               frameon=False, ncols=2, handlelength=2.5, handletextpad=.6,
               columnspacing=1.3, fontsize=9.5)
    fig.savefig(directory / "accuracy_time.pdf", metadata={"CreationDate": None})
    fig.savefig(directory / "accuracy_time.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "runs/accuracy_time/out",
                        help="directory containing points.csv and receiving the PDF and PNG")
    draw(parser.parse_args().directory)
