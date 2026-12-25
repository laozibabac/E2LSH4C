"""Render the robustness measurements as a publication table in PDF and PNG."""

import argparse
import csv
import math
from pathlib import Path
import sys

from matplotlib import rc_context
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import ROOT
from robustness.outliers import GROUPS
from tables import METHODS, NAMES

DATASETS = ("text", "fashion", "sift", "gist")
ALGORITHMS = ("e2", "qt")
ROWS = {"clean": (0, 1, 0), "original": (1, 1, 1), **GROUPS}
SECTIONS = (
    ("Controls", ("clean", "original")),
    ("Equal radii", tuple(g for g, (_, ratio, _) in GROUPS.items() if ratio == 1)),
    ("Multi-scale", tuple(g for g, (_, ratio, _) in GROUPS.items() if ratio > 1)),
)


def read_errors(path):
    required = {(ds, group, method) for ds in DATASETS for group in ROWS for method in ALGORITHMS}
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["ds"], row["group"], row["method"]
            error = float(row["mare_pct"])
            if key not in required or key in values or not 0 <= error < math.inf:
                raise ValueError(f"Unexpected, duplicate or invalid record in {path}: {row}")
            values[key] = error
    if missing := required - values.keys():
        raise ValueError(f"Missing measurement in {path}: {min(missing)}")
    return values


def table(errors):
    # Coordinates and type sizes are in points. The two file formats share one layout.
    ink, muted, accent, thin = "#152637", "#455666", "#006961", "#abbac3"
    step = 24
    width, height = 856, 90 + step * len(ROWS) + 6 * (len(SECTIONS) - 1) + 33
    left, right, first = 14, width - 14, 250
    pair = (right - first) / len(DATASETS)
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def label(x, y, text, size=11, *, align="center", bold=False, serif=False, color=ink):
        ax.text(x, y, text, fontsize=size, color=color, ha=align, va="center",
                family="STIXGeneral" if serif else "DejaVu Sans",
                weight="bold" if bold else "normal")

    def rule(y, x0=left, x1=right, color=thin, weight=.55):
        ax.plot((x0, x1), (y, y), lw=weight, color=color, solid_capstyle="butt")

    label(left, 21, "Robustness to multiple outliers", 20, align="left", serif=True, bold=True)
    label(right, 21, "Mean absolute relative error (%)", 12, align="right", color=muted)
    rule(39, color=ink, weight=1.35)
    label((left + first - 7) / 2, 54, "Outlier configuration", 14, serif=True, bold=True)
    rule(66, left, first - 7)
    for x, name in ((50, "Profile"), (112, "Group"), (164, "Count"), (216, "Strength")):
        label(x, 78, name, 10.3, color=muted)

    columns = {}
    for j, ds in enumerate(DATASETS):
        start = first + pair * j
        label(start + pair / 2, 54, NAMES[ds], 14, serif=True, bold=True)
        rule(66, start + 6, start + pair - 6)
        for i, method in enumerate(ALGORITHMS):
            x = start + pair * (.27 + .46 * i)
            columns[ds, method] = x
            label(x, 78, METHODS[method], 10.3, color=muted)
    rule(90, color=ink, weight=.85)

    y = 90
    for section, (profile, groups) in enumerate(SECTIONS):
        if section:
            rule(y + 3, color="#8194a2", weight=.7)
            y += 6
        label(left + 3, y + step * len(groups) / 2, profile, 10.9, align="left", bold=True)
        for group in groups:
            count, _, scale = ROWS[group]
            mid = y + step / 2
            label(112, mid, group.capitalize(), 11.1)
            label(164, mid, str(count), 12.9, serif=True)
            label(216, mid, f"{scale:g}×" if count else "—", 12.9, serif=True)
            for ds in DATASETS:
                lower = min(errors[ds, group, m] for m in ALGORITHMS)
                for method in ALGORITHMS:
                    value = errors[ds, group, method]
                    best = value == lower
                    label(columns[ds, method], mid, f"{value:.4f}", 14, serif=True,
                          bold=best, color=accent if best else ink)
            y += step
    rule(y, color=ink, weight=1.35)
    label(left, y + 17, "Strength is measured relative to the original outlier’s mean contribution.", 10.3,
          align="left", color=muted)
    label(right, y + 17, "Bold marks the lower error in each pair.", 10.3, align="right", color=accent)
    return fig


def draw(directory):
    values = read_errors(directory / "summary.csv")
    with rc_context({"pdf.fonttype": 42}):
        fig = table(values)
        fig.savefig(directory / "robustness.pdf", metadata={"CreationDate": None})
        fig.savefig(directory / "robustness.png", dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "runs/robustness",
                        help="directory containing summary.csv and receiving the PDF and PNG")
    draw(parser.parse_args().directory)
