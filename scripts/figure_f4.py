"""F4. Compare C4–C6 across training seeds and data splits on common percentage-point axes."""
import argparse
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from statistics import mean

from scripts.b_statistics import SPLITS
from scripts.f1_inputs import PAIRS, SEEDS
from scripts.figure_c import BLUE, INK, MUTED, RULE, RUST, TEAL, _Canvas
from scripts.figure_f1 import _bar
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


BA, GAP = HEADLINES
TITLES = {"C4": "EG within each model family", "C5": "Postprocessor minus parent", "C6": "CEO minus TO by parent"}
ORDER = {k: v for k, v in PAIRS.items() if k[0] in TITLES}
ROSTERS = {"A": SEEDS, "B": SPLITS}
VIEWS = {"A": ("fixed_test", "combined"), "B": ("split",)}
COLORS = {"fixed_test": TEAL, "combined": RUST, "split": BLUE}
TOL = 1e-12


@dataclass(frozen=True)
class Estimate:
    point: float | None
    intervals: dict


@dataclass(frozen=True)
class Experiment:
    count: int
    fixed: bool
    outcomes: dict


@dataclass(frozen=True)
class Row:
    contrast: str
    arms: tuple
    experiments: dict


def _estimate(metric, experiment, paired, fixed):
    """Use each contrast's own paired blocks, including C6 when either C5 comparison is incomplete."""
    roster = ROSTERS[experiment]
    blocks = metric["block_values"]
    if blocks.keys() != set(map(str, roster)) or [s for s in roster if blocks[str(s)] is not None] != paired:
        raise ValueError("F4 endpoint and paired block IDs disagree")
    values = [blocks[str(s)] for s in paired]
    point = metric["estimate"]
    if (any(not -1 <= v <= 1 for v in values) or (point is None) != (not values)
            or (values and not isclose(point, mean(values), abs_tol=TOL, rel_tol=0))
            or (fixed and len(set(values)) != 1)):
        raise ValueError("F4 mean or invariant flag disagrees with the paired differences")
    intervals = {}
    for view in VIEWS[experiment]:
        bounds = metric[view]["interval"]
        if bounds is not None:
            lo, hi = bounds
            if len(values) < 2 or not -1 <= lo <= hi <= 1:
                raise ValueError("F4 interval has invalid limits or insufficient matched blocks")
            if view != "combined" and not min(values)-TOL <= lo <= hi <= max(values)+TOL:
                raise ValueError("F4 seed or split interval exceeds the observed range")
        if fixed and view == "fixed_test":
            if bounds is None:
                raise ValueError("Missing F4 fixed-test verification")
            bounds = None
        intervals[view] = None if bounds is None else (100*bounds[0], 100*bounds[1])
    return Estimate(None if point is None else point*100, intervals)


def _experiment(row, name):
    record = row[name]
    paired, fixed = record["paired"], record["verified_fixed"]
    lr = all(row[side].rstrip(")").endswith("-LR") for side in ("left", "right"))
    if type(fixed) is not bool or fixed and not (name == "A" and lr and len(paired) == len(SEEDS)):
        raise ValueError("Unexpected F4 training-seed invariance claim")
    outcomes = {key: _estimate(record["endpoints"][key], name, paired, fixed) for key in HEADLINES}
    return Experiment(len(paired), fixed, outcomes)


def collect(reports):
    panels = {}
    if len(ORDER) != 22 or tuple(SEEDS) != tuple(range(1000, 1030)) or tuple(SPLITS) != tuple(range(2000, 2010)):
        raise ValueError("Unexpected F4 design")
    for ds, report in reports:
        rows = report["comparisons"]
        if (ds in panels or ds != report["dataset"]
                or [(r["contrast"], r["tag"]) for r in rows] != list(ORDER)):
            raise ValueError("Unexpected F4 dataset or comparison inventory")
        panel = panels[ds] = []
        for row, arms in zip(rows, ORDER.values(), strict=True):
            if (row["left"], row["right"]) != arms:
                raise ValueError("Unexpected F4 arm order or comparator")
            panel.append(Row(row["contrast"], arms, {name: _experiment(row, name) for name in ROSTERS}))
    if panels.keys() != DATASET_NAMES.keys():
        raise ValueError("Expected all four F4 datasets")
    return panels


def _axis(panel, key):
    """One symmetric scale per outcome covers both experiments and every displayed interval."""
    points = []
    for row in panel:
        for experiment in row.experiments.values():
            data = experiment.outcomes[key]
            if data.point is not None:
                points.append(data.point)
            for bounds in data.intervals.values():
                if bounds is not None:
                    points.extend(bounds)
    peak = max(map(abs, points), default=0.)
    limit = next(v for v in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100) if v >= peak)
    n = 3 if limit % 3 == 0 else 5 if limit in (5, 10, 25, 50) else 4
    return tuple(limit*j/n for j in range(-n, n+1))


SPAN, STRIDE = 475, 810
X = {BA: 416, GAP: 416+STRIDE}
WIDTH = X[GAP]+STRIDE
TOP, HEAD, STEP = 147, 80, 75
# Keep the split marker clear of both caps even for a very narrow interval.
MEAN_Y = {"A": -14, "B": 15}
BAR_Y = {"fixed_test": -25, "combined": -3, "split": 26}


def _position(start, axis, value):
    return start + SPAN*(value-axis[0])/(axis[-1]-axis[0])


def _number(pp):
    """Two decimals in percentage points, three below 0.005; floating-point residue below 0.0005 is 0.00."""
    if pp is None:
        return "—"
    if abs(pp) < .0005:
        return "0.00"
    return format(pp, "+.2f" if abs(pp) >= .005 else "+.3f").replace("-", "−")


def _marker(ax, x, y, experiment):
    a = experiment == "A"
    ax.plot(x, y, marker="D" if a else "o", markersize=6 if a else 7,
            color=INK if a else BLUE, markeredgecolor="white", markeredgewidth=.7, zorder=3)


def _section(canvas, y, contrast, axes):
    label, ax = canvas.label, canvas.ax
    ax.hlines(y, 26, WIDTH-26, colors=RULE, linewidth=1.)
    label(26, y+25, contrast, 13, BLUE, bold=True)
    label(76, y+25, TITLES[contrast], 12, bold=True)
    label(26, y+58, "First system − second system", 11, MUTED, bold=True)
    label(329, y+58, "Pairs", 11, MUTED, bold=True, align="center")
    for key, x in X.items():
        label(x, y+25, f"{HEADLINES[key]}   (pp)", 13, bold=True)
        direction = "Positive" if key == BA else "Negative"
        label(x+287, y+25, f"{direction} differences favor the first system.", 11, MUTED)
        for value in axes[key]:
            tick = f"{value:+g}".replace("-", "−") if value else "0"
            label(_position(x, axes[key], value), y+58, tick, 10.5, MUTED, bold=value == 0, align="center")
        label(x+SPAN+66, y+58, "Mean", 11, MUTED, bold=True, align="center")
        label(x+SPAN+213, y+58, "95% interval", 11, MUTED, bold=True, align="center")
    ax.hlines(y+HEAD, 26, WIDTH-26, colors=RULE, linewidth=.9)


def _draw_outcome(canvas, x, y, axis, key, name, experiment):
    label, ax = canvas.label, canvas.ax
    data = experiment.outcomes[key]
    number = _number(data.point)
    mid = y+MEAN_Y[name]
    if data.point is not None:
        _marker(ax, _position(x, axis, data.point), mid, name)
    else:
        label(x+SPAN/2, mid, "No matched pairs", 10.5, MUTED, align="center")
    label(x+SPAN+95, mid, number, 12, INK if name == "A" else BLUE, bold=True, align="right")
    for view, bounds in data.intervals.items():
        dy = y+BAR_Y[view]
        color = COLORS[view]
        fixed = experiment.fixed and view == "fixed_test"
        if fixed:
            ax.plot(_position(x, axis, data.point), dy, marker="s", markersize=4.6, color=color)
        elif bounds is not None:
            _bar(ax, dy, _position(x, axis, bounds[0]), _position(x, axis, bounds[1]), color)
        interval = "—" if bounds is None else f"[{_number(bounds[0])}, {_number(bounds[1])}]"
        label(x+SPAN+213, dy, f"{number}   Fixed" if fixed else interval,
              11, color, bold=fixed, align="center")


def draw(dataset, panel, *, dpi=175):
    from matplotlib.patches import Rectangle

    bottom = TOP+len(TITLES)*HEAD+STEP*len(panel)
    canvas = _Canvas(WIDTH, bottom+224, dpi)
    label, ax = canvas.label, canvas.ax
    axes = {k: _axis(panel, k) for k in HEADLINES}
    label(26, 33, f"{DATASET_NAMES[dataset]}   /   Exponentiated Gradient and postprocessing", 21, bold=True)
    label(WIDTH-26, 33, "F4    /    EXPERIMENTS A AND B", 12, MUTED, bold=True, align="right")
    label(26, 70, "Each row compares two systems in percentage points (pp). A and B share an axis for each outcome. "
          "Markers show paired means and lines show pointwise 95% bootstrap intervals.", 12, MUTED)
    for x, name, title in ((34, "A", "Training seeds 1000–1029 on s0"), (1090, "B", "Splits s0–s9 at training seed 1000")):
        _marker(ax, x, 111, name)
        label(x+18, 111, f"{name}    {title}", 12, INK if name == "A" else BLUE, bold=True)
    for x, view, title in ((403, "fixed_test", "Fixed test"), (675, "combined", "Combined"), (1540, "split", "Split interval")):
        _bar(ax, 111, x, x+45, COLORS[view])
        label(x+61, 111, title, 11.5, COLORS[view], bold=True)
    for x in X.values():
        ax.vlines(x-34, TOP, bottom, colors=RULE, linewidth=.85)
    y, previous = TOP, None
    for row in panel:
        if row.contrast != previous:
            _section(canvas, y, row.contrast, axes)
            y += HEAD
            index = 0
            previous = row.contrast
        # C4 groups the two comparators per family, C5 the two children per parent.
        size = 1 if row.contrast == "C6" else 2
        if (index // size) % 2:
            ax.add_patch(Rectangle((26, y), WIDTH-52, STEP, facecolor="#f3f7fa", linewidth=0, zorder=0))
        if index:
            ax.hlines(y, 26, WIDTH-26, colors=RULE if index % size == 0 else "#e0e8ec", linewidth=.65)
        mid = y+STEP/2
        label(26, mid, " − ".join(row.arms), 11.5)
        for name, experiment in row.experiments.items():
            count, total = experiment.count, len(ROSTERS[name])
            partial = count < total
            color = INK if name == "A" else BLUE
            label(276, mid+MEAN_Y[name], name, 11, color, bold=True)
            label(333, mid+MEAN_Y[name], f"{count}/{total}" + (" †" if partial else ""), 11,
                  RUST if partial else color, bold=partial, align="center")
        for key, x in X.items():
            for value in axes[key]:
                ax.vlines(_position(x, axes[key], value), y, y+STEP, colors="#8ea4b0" if value == 0 else "#dde6ea",
                          linewidth=.95 if value == 0 else .6)
            for name, experiment in row.experiments.items():
                _draw_outcome(canvas, x, mid, axes[key], key, name, experiment)
        y += STEP
        index += 1

    ax.hlines(bottom, 26, WIDTH-26, colors=RULE, linewidth=1.)
    incomplete = any(e.count < len(ROSTERS[n]) for row in panel for n, e in row.experiments.items())
    foot = [
        "A resamples paired training seeds on the fixed test set. The combined interval also resamples "
        + ("whole test entities" if dataset == "adult" else "test rows")
        + " within groups and outcomes. Fixed marks a verified seed-invariant value.",
        "B resamples paired splits. Their test sets overlap. A and B share split s0 at training seed 1000. "
        "Both use prediction seed 3000 and 10,000 draws per interval.",
        "C6 uses only runs where both postprocessors succeeded on the same parent. "
        + ("† Incomplete rows describe only the available pairs. " if incomplete else "All rows have complete pairs. ")
        + "A dash marks an unavailable result. Axis ranges vary by dataset.",
        "B and RW in system names denote baseline and reweighted training. LR = logistic regression   ·   RF = random forest"
        "   ·   NN = neural control   ·   ADB = adversarial debiasing",
        "EG = Exponentiated Gradient   ·   CEO = calibrated equalized odds   ·   TO = threshold optimization   "
        "·   Parentheses identify the fitted parent.",
    ]
    for j, line in enumerate(foot):
        label(26, bottom+31+j*36, line, 11.5, MUTED)
    return canvas.save()


def main(argv=None):
    from scripts.t5_tables import verified_reports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args(argv)
    verified_ledger(FROZEN, require_frozen=True)
    panels = collect(verified_reports(args.tables))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ds, panel in panels.items():
        target = args.output_dir / f"{ds}-f4.png"
        atomic_write(target, draw(ds, panel))
        print(target, flush=True)


if __name__ == "__main__":
    main()
