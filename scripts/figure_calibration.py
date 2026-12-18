"""Experiment A. Plot the six parents' group reliability diagrams at training seed 1000."""
import argparse
from itertools import combinations
from math import fsum, hypot, isclose, sqrt
from pathlib import Path

from research.registry import CORE
from scripts.figure_c import BLUE, INK, MUTED, RULE, TEAL, _Canvas, _shade
from scripts.reproduce import DATASET_NAMES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


PARENTS = {"B-LR": "Baseline logistic regression", "RW-LR": "Reweighted logistic regression",
           "B-RF": "Baseline random forest", "RW-RF": "Reweighted random forest",
           "NN": "Neural control", "ADB": "Adversarial debiasing"}
GROUPS = {"german": ("Age ≤ 25", "Age > 25"), "taiwan": ("Female", "Male"),
          "adult": ("Other race categories", "White"), "compas": ("Other race categories", "Caucasian")}
FAVORABLE = {"german": "good credit risk", "compas": "no recorded two-year recidivism",
             "adult": "income above $50K", "taiwan": "no default next month"}
PARTS = ("validation", "test")
TOL = 1e-12


def _close(a, b):
    return a is not None and isclose(a, b, rel_tol=0, abs_tol=TOL)


def _counts(record):
    n, k = record["n"], record["favorable"]
    if type(n) is not int or type(k) is not int or not 0 <= k <= n:
        raise ValueError("Invalid calibration counts")
    if n == 0:
        if record["mean_score"] is not None or record["observed_rate"] is not None:
            raise ValueError("Empty calibration bin has a plotted value")
    elif not _close(record["observed_rate"], k/n) or not 0 <= record["mean_score"] <= 1:
        raise ValueError("Inconsistent calibration proportion or mean score")
    return n, k


def _check(record):
    """Check the ten-bin partition, its pooled rates and feasible bounds on the raw Brier score."""
    total, favorable = _counts(record)
    bins = record["bins"]
    if not total or len(bins) != 10:
        raise ValueError("Expected a nonempty calibration group split into ten bins")
    lower = upper = 0.
    for i, item in enumerate(bins):
        lo, hi = i/10, (i+1)/10
        if item["index"] != i or not _close(item["lower"], lo) or not _close(item["upper"], hi):
            raise ValueError("Unexpected calibration bin order or boundaries")
        n, k = _counts(item)
        if not n:
            continue
        score = item["mean_score"]
        if score < lo-TOL or (i != 9 and score >= hi):
            raise ValueError("Mean score outside its calibration bin")
        # Bin counts and score bounds enclose the individual losses. A binned
        # calibration curve alone cannot reconstruct a Brier score exactly.
        lower += max(k*(1-hi)**2 + (n-k)*lo**2, n*(score-k/n)**2)
        upper += k*(1-lo)**2 + (n-k)*hi**2
    if (sum(b["n"] for b in bins) != total or sum(b["favorable"] for b in bins) != favorable
            or not _close(record["mean_score"], fsum(b["n"]*b["mean_score"] for b in bins if b["n"])/total)):
        raise ValueError("Calibration bins disagree with the group counts or score")
    if not lower/total-TOL <= record["brier_score"] <= upper/total+TOL:
        raise ValueError("Brier score incompatible with the calibration bins")
    return total, favorable


def collect(reports):
    """Use only the shared s0/m0 assignments. Preserve the partition and protected group explicitly."""
    panels = {}
    for ds, report in reports:
        if (ds in panels or report["dataset"] != ds or report["runs"].keys() != set(CORE)
                or tuple(PARENTS) != tuple(CORE)):
            raise ValueError("Unexpected calibration dataset or parent inventory")
        panels[ds] = {}
        for part in PARTS:
            for group in ("0", "1"):
                cells = {n: report["runs"][n]["1000"]["partitions"][part][group] for n in CORE}
                if len({_check(record) for record in cells.values()}) != 1:
                    raise ValueError(f"{ds} {part} group {group}: parent populations disagree")
                panels[ds][part, group] = cells
    if panels.keys() != DATASET_NAMES.keys():
        raise ValueError("Expected all four calibration datasets")
    return panels


def _points(record):
    """A point uses the empirical score mean, never the bin midpoint. Empty bins have no point."""
    return [(b["mean_score"], b["observed_rate"], b["n"]) for b in record["bins"] if b["n"]]


def _markers(record, side):
    """Shrink all markers in a panel together if adjacent bins would overlap at their true coordinates."""
    points = [(p, y, sqrt(24+175*n/record["n"])) for p, y, n in _points(record)]
    scale = 1.
    for (p, y, d), (q, z, e) in combinations(points, 2):
        distance_pt = side * hypot(p-q, y-z) * 72/100
        scale = min(scale, .9*distance_pt / ((d+e)/2))
    return [(p, y, d*scale) for p, y, d in points]


def _diagram(canvas, record, x, y, side, color):
    ax, label = canvas.ax, canvas.label
    label(x+side/2, y-26, f"Brier score   {record['brier_score']:.4f}", 11, INK, bold=True, align="center")
    for j in range(6):
        dx, dy = x+side*j/5, y+side*(1-j/5)
        tick = f"{j*20}%"
        line = RULE if j in (0, 5) else "#e2e9eb"
        ax.hlines(dy, x, x+side, color=line, linewidth=.65)
        ax.vlines(dx, y, y+side, color=line, linewidth=.65)
        label(dx, y+side+19, tick, 9.5, MUTED, align="center")
        label(x-10, dy, tick, 9.5, MUTED, align="right")
    ax.plot([x, x+side], [y+side, y], linestyle=(0, (4, 3)), color="#687f8b", linewidth=1, zorder=2.1)
    for score, observed, diameter in _markers(record, side):
        ax.scatter(x+score*side, y+(1-observed)*side, s=diameter**2, edgecolors="white",
                   linewidths=min(.6, .1*diameter), color=color, zorder=2.5)
    for i, b in enumerate(record["bins"]):
        n = b["n"]
        shades = _shade(color, (n/record["n"])**.5) if n else ("#f4f6f7", "#657883")
        canvas.cell(x+i*side/10, y+side+37, side/10, 26, str(n), shades, 8 if n >= 1000 else 9.5)


def draw(dataset, panel, *, dpi=175):
    """Keep one square per group, partition and fitted parent, all with the same 0 to 1 axes."""
    left, side, stride = 274, 320, 392
    top, step = 262, 451
    width = left + 5*stride + side + 34
    bottom = top + (len(panel)-1)*step + side + 82
    canvas = _Canvas(width, bottom+130, dpi)
    ax, label = canvas.ax, canvas.label
    label(30, 37, f"{DATASET_NAMES[dataset]}   /   How well do predicted probabilities match observed outcomes?",
          21, bold=True)
    label(width-30, 37, "EXPERIMENT A    /    CALIBRATION", 12, MUTED, bold=True, align="right")
    label(30, 82, f"The favorable outcome is {FAVORABLE[dataset]}. "
          "Each panel shows the parent model’s scores before calibrated equalized odds on split s0 at training seed 1000.",
          13, MUTED)
    ax.hlines(109, 30, width-30, colors=RULE, linewidth=.85)
    label(30, 139, "Horizontal axis", 11.5, bold=True)
    label(207, 139, "Mean predicted probability in each bin", 11.5, MUTED)
    label(695, 139, "Vertical axis", 11.5, bold=True)
    label(843, 139, "Observed favorable proportion", 11.5, MUTED)
    ax.plot([1280, 1336], [139, 139], linestyle=(0, (4, 3)), color="#687f8b", linewidth=1)
    label(1350, 139, "Perfect calibration", 11.5, MUTED)
    label(1660, 139, "Above the line, the model underestimates the favorable outcome rate.", 11.5, MUTED)
    ax.hlines(164, 30, width-30, colors=RULE, linewidth=.85)
    for i, (name, title) in enumerate(PARENTS.items()):
        center = left + i*stride + side/2
        label(center, 191, f"{title}  ({name})", 12, bold=True, align="center")
    for j, ((part, group), cells) in enumerate(panel.items()):
        y = top + j*step
        color = TEAL if group == "0" else BLUE
        ax.hlines(y-49, 30, width-30, colors=RULE, linewidth=1.3 if j == 2 else .8)
        label(30, y+17, part.title(), 16, bold=True)
        label(30, y+65, f"Group {group}" + (" · reference" if group == "1" else ""), 12, color, bold=True)
        label(30, y+95, GROUPS[dataset][int(group)], 11.5, color)
        example = cells[CORE[0]]
        label(30, y+157, f"{example['n']:,} observations", 11.5, MUTED)
        label(30, y+190, f"{example['favorable']:,} favorable", 11.5, MUTED)
        label(30, y+225, f"{example['observed_rate']:.1%} favorable", 12, bold=True)
        label(30, y+side+50, "Rows per bin", 11, MUTED, bold=True)
        for i, parent in enumerate(CORE):
            _diagram(canvas, cells[parent], left+i*stride, y, side, color)
    ax.hlines(bottom, 30, width-30, colors=RULE, linewidth=.9)
    label(30, bottom+29, "The ten score bins run from 0% to 100% in steps of ten percentage points. Each bin includes "
          "its lower boundary. Only the last bin includes its upper boundary. Empty bins have no point.", 11.5, MUTED)
    label(30, bottom+63, "Within each panel, larger dots indicate more rows in a bin. The strip gives exact counts "
          "in bin order. Bins with few observations can have extreme outcome rates.", 11.5, MUTED)
    label(30, bottom+97, "The Brier score is the mean squared error of the original probabilities against binary "
          "outcomes. Lower values are better. These panels describe one training seed. The tables report all 30.", 11.5, MUTED)
    return canvas.save()


def main(argv=None):
    from scripts.calibration_tables import verified_reports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args(argv)
    verified_ledger(FROZEN, require_frozen=True)
    panels = collect(verified_reports(args.tables))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, panel in panels.items():
        target = args.output_dir / f"{dataset}-a-calibration.png"
        atomic_write(target, draw(dataset, panel))
        print(target, flush=True)


if __name__ == "__main__":
    main()
