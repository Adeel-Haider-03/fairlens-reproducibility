"""F1. Matched training-seed differences and both interval views for Experiment A."""
import argparse
from collections import Counter
from dataclasses import dataclass
from math import isclose, sqrt
from pathlib import Path
from statistics import mean

from scripts.figure_c import BLUE, INK, MUTED, RULE, RUST, TEAL, _Canvas, _number
from scripts.reliability_a import SEEDS, TAGS
from scripts.reproduce import DATASET_NAMES, HEADLINES, arm_labels, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


BA, GAP = HEADLINES
PAIRS = {(c, t): arm_labels(c, t)[0] for c, tags in TAGS.items() for t in tags}
TOL = 1e-12
DOT = "#476784"


@dataclass(frozen=True)
class Outcome:
    values: tuple
    estimate: float | None
    fixed: tuple | None
    combined: tuple | None


@dataclass(frozen=True)
class Row:
    contrast: str
    comparison: str
    paired: int
    reason: str | None
    outcomes: dict


def _interval(view, values, fixed):
    """Do not substitute an interval conditional on the valid resamples for the full interval."""
    n = view["valid_replicates"]
    invalid = view["undefined_replicates"]
    interval, conditional = view["interval"], view["valid_only_interval"]
    if (min(n, invalid) < 0 or n+invalid != (10_000 if len(values) >= 2 else 0)
            or (conditional is None) != (n == 0) or interval != (None if invalid else conditional)):
        raise ValueError("F1 intervals disagree with the numbers of bootstrap draws")
    if conditional is not None:
        lo, hi = conditional
        a, b = (min(values), max(values)) if fixed else (-1, 1)
        if not a-TOL <= lo <= hi <= b+TOL:
            raise ValueError("F1 interval outside its possible range")
    return tuple(x*100 for x in interval) if interval else None


def _outcome(metric, seeds, reason):
    blocks = metric["block_values"]
    if blocks.keys() != set(map(str, SEEDS)):
        raise ValueError("F1 requires all 30 training-seed positions")
    values = tuple(blocks[str(s)] for s in SEEDS)
    observed = [v for v in values if v is not None]
    point = metric["estimate"]
    if ([s for s, v in zip(SEEDS, values) if v is not None] != seeds
            or any(not -1 <= v <= 1 for v in observed)
            or (point is None) != (not observed)
            or (observed and not isclose(point, mean(observed), abs_tol=TOL, rel_tol=0))):
        raise ValueError("F1 estimate or training seeds disagree with the paired differences")
    fixed = _interval(metric["fixed_test"], observed, True)
    combined = _interval(metric["combined"], observed, False)
    if reason:
        if (len(seeds) != len(SEEDS) or len(set(observed)) != 1 or fixed is None
                or (reason == "Forced" and (point != 0 or combined != (0, 0)))):
            raise ValueError("F1 verified fixed difference disagrees with the observed values")
        fixed = None
    # Collapse binary64 subtraction noise at exact ties only for drawing dots.
    # The estimate and both interval views above use the unrounded evidence.
    return Outcome(tuple(None if v is None else 100*round(v, 12) for v in values),
                   None if point is None else 100*point, fixed, combined)


def collect(reports):
    panels = {}
    if len(PAIRS) != 39 or tuple(SEEDS) != tuple(range(1000, 1030)):
        raise ValueError("Unexpected F1 design")
    for ds, report in reports:
        rows = report["comparisons"]
        if (ds in panels or ds != report["dataset"] or
                [(r["contrast"], r["tag"]) for r in rows] != list(PAIRS)):
            raise ValueError("Unexpected F1 dataset or comparison inventory")
        panel = panels[ds] = []
        for row in rows:
            key = row["contrast"], row["tag"]
            names = row["left"], row["right"]
            if PAIRS[key] != names or type(row["verified_fixed"]) is not bool:
                raise ValueError("Unexpected F1 arms or fixed-path classification")
            reason = row["fixed_reason"]
            if (bool(reason) != row["verified_fixed"]
                    or reason not in (None, "invariant paths", "forced fallback")
                    or reason == "invariant paths" and not all(n.rstrip(")").endswith("-LR") for n in names)
                    or reason == "forced fallback" and not (key[0] == "C7" and names[1] == "RW-RF")):
                raise ValueError("Unrecognized F1 invariant comparison")
            reason = {None: None, "invariant paths": "Fixed", "forced fallback": "Forced"}[reason]
            seeds = row["paired_seeds"]
            data = {k: _outcome(row["endpoints"][k], seeds, reason) for k in HEADLINES}
            panel.append(Row(key[0], " − ".join(names), len(seeds), reason, data))
    if panels.keys() != DATASET_NAMES.keys():
        raise ValueError("Expected all four F1 datasets")
    return panels


def _limit(panel, key):
    """A single symmetric axis covers every seed and both intervals for this dataset and endpoint."""
    values = [v for outcome in (row.outcomes[key] for row in panel)
              for v in (*outcome.values, *(outcome.fixed or ()), *(outcome.combined or ())) if v is not None]
    peak = max(map(abs, values), default=0)
    return next(x for x in (1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 30, 40, 50, 60, 75, 90, 100) if x >= peak)


def _ticks(x, limit):
    count = 3 if limit % 3 == 0 else 2
    for j in range(-count, count+1):
        yield x+SPAN*(j+count)/(2*count), limit*j/count


def _dots(positions, height=25):
    """Pack coincident values by area and nearby values vertically, preserving horizontal positions."""
    counts = Counter(positions)
    if not counts:
        return []
    base = 4.3
    while True:
        dots = []
        for x, n in counts.most_common():
            r = base*sqrt(n)/2
            choices = [0.]
            for u, v, s in dots:
                distance = (r+s+.15*base)**2 - (u-x)**2
                if distance > 0:
                    choices.extend((v-sqrt(distance), v+sqrt(distance)))
            # The closest legal offset lies at zero or touches a previous dot.
            y = min((a for a in choices if all((u-x)**2 + (v-a)**2 + 1e-9 >= (r+s+.15*base)**2
                                              for u, v, s in dots)), key=abs)
            dots.append((x, y, r))
        low, high = min(y-r for x, y, r in dots), max(y+r for x, y, r in dots)
        if high-low <= height:
            return [(x, y-(low+high)/2, r) for x, y, r in dots]
        base *= .9


def _bar(ax, y, a, b, color):
    ax.hlines(y, a, b, colors=color, linewidth=1.85)
    ax.vlines([a, b], y-3, y+3, colors=color, linewidth=1.1)


def _bounds(interval):
    return "—" if interval is None else f"[{_number(interval[0], True)}, {_number(interval[1], True)}]"


SPAN, STRIDE = 510, 965
X = {BA: 411, GAP: 411+STRIDE}


def _plot(canvas, data, reason, x, y, limit):
    def pos(v):
        return x + SPAN*(.5+.5*v/limit)

    label, ax = canvas.label, canvas.ax
    positions = [pos(v) for v in data.values if v is not None]
    dots = _dots(positions)
    if dots:
        ax.scatter([u for u, v, r in dots], [y-11+v for u, v, r in dots],
                   s=[(1.44*r)**2 for u, v, r in dots], color=DOT, linewidth=0, zorder=2.2)
        for u, v, r in dots:
            if r >= 10:
                label(u, y-11+v, str(positions.count(u)), 8.3, "white", bold=True, align="center")
        ax.plot(pos(data.estimate), y+12, marker="D", markersize=4.4, color=INK,
                markeredgecolor="white", markeredgewidth=.45, zorder=3)
    else:
        label(x+SPAN/2, y, "No matched pairs", 10.5, MUTED, align="center")
    for bar, dy, color in ((data.fixed, 6, TEAL), (data.combined, 18, RUST)):
        if bar is not None:
            _bar(ax, y+dy, pos(bar[0]), pos(bar[1]), color)
    if reason:
        ax.plot(pos(data.estimate), y+6, marker="s", markersize=3.6, color=TEAL)
    number = _number(data.estimate, True)
    label(x+SPAN+89, y, number, 11.5, INK, bold=True, align="right")
    label(x+SPAN+182, y, f"{number}   {reason}" if reason else _bounds(data.fixed),
          10.5, TEAL, bold=bool(reason), align="center")
    label(x+SPAN+347, y, _bounds(data.combined), 10.5, RUST, align="center")


def draw(dataset, panel, *, dpi=175):
    from matplotlib.patches import Rectangle

    top, step, gap = 158, 54, 40
    width, bottom = X[GAP]+STRIDE, top+len(panel)*step+3*gap
    limits = {key: _limit(panel, key) for key in HEADLINES}
    canvas = _Canvas(width, bottom+251, dpi)
    ax, label = canvas.ax, canvas.label
    label(26, 34, f"{DATASET_NAMES[dataset]}   /   Paired differences across training seeds", 21, bold=True)
    label(width-26, 34, "F1    /    EXPERIMENT A", 12, MUTED, bold=True, align="right")
    label(26, 72, "Each difference is the first system minus the second, in percentage points (pp). "
          "Pairs match training seeds 1000–1029 on test split s0 at prediction seed 3000.", 12, MUTED)
    ax.scatter([1484, 1495, 1512], [72, 72, 72], s=[14, 28, 95], color=DOT, linewidth=0)
    label(1530, 72, "Seed differences", 11.5, MUTED)
    ax.plot(1705, 72, marker="D", markersize=5, color=INK)
    label(1720, 72, "Mean", 11.5, bold=True)
    for x, txt, color in ((1815, "Fixed-test 95%", TEAL), (2070, "Combined 95%", RUST)):
        _bar(ax, 72, x, x+42, color)
        label(x+56, 72, txt, 11.5, color, bold=True)
    ax.hlines(104, 26, width-26, colors=RULE, linewidth=.9)
    label(26, 133, "Matched training runs", 13, bold=True)
    for key, title in HEADLINES.items():
        x = X[key]
        label(x, 133, f"{title}   (pp)", 14, bold=True)
        direction = "Positive" if key == BA else "Negative"
        label(x+320, 133, f"{direction} differences favor the first system.", 11.5, MUTED)
        ax.vlines(x-33, 112, bottom, colors=RULE, linewidth=.8)
    y, previous = top, None
    for i, row in enumerate(panel):
        first = previous != row.contrast
        if first and row.contrast in ("C1", "C5", "C6"):
            label(26, y+18, "ID", 10.5, MUTED, bold=True)
            label(72, y+18, "Comparison", 10.5, MUTED, bold=True)
            label(332, y+18, "Pairs", 10.5, MUTED, bold=True, align="center")
            for key, x in X.items():
                for dx, title, color in ((62, "Mean", INK), (182, "Fixed-test 95%", TEAL), (347, "Combined 95%", RUST)):
                    label(x+SPAN+dx, y+18, title, 10.5, color, bold=True, align="center")
                for dx, tick in _ticks(x, limits[key]):
                    text = f"{tick:+g}".replace("-", "−") if tick else "0"
                    label(dx, y+18, text, 10.5, MUTED, bold=tick == 0, align="center")
            y += gap
        if first:
            label(26, y+step/2, row.contrast, 11, BLUE, bold=True)
        if i % 2:
            ax.add_patch(Rectangle((26, y), width-52, step, facecolor="#f5f8fa", linewidth=0, zorder=0))
        ax.hlines(y, 26, width-26, colors=RULE if first else "#e2eaee", linewidth=.8 if first else .45)
        label(72, y+step/2, row.comparison, 11)
        partial = row.paired != len(SEEDS)
        label(332, y+step/2, f"{row.paired}/30" + (" †" if partial else ""), 10.5,
              RUST if partial else MUTED, bold=partial, align="center")
        for key, x in X.items():
            for dx, tick in _ticks(x, limits[key]):
                ax.vlines(dx, y, y+step, colors="#97aab3" if tick == 0 else "#dde6ea",
                          linewidth=.85 if tick == 0 else .55)
            _plot(canvas, row.outcomes[key], row.reason, x, y+step/2, limits[key])
        y += step
        previous = row.contrast

    ax.hlines(bottom, 26, width-26, colors=RULE, linewidth=.9)
    foot = [
        "Dot area reflects the number of equal differences within a strip. The largest dots show their counts. "
        "Vertical offsets separate nearby values. "
        + ("† Incomplete comparisons use only matched pairs." if any(r.paired < len(SEEDS) for r in panel)
           else "All 39 comparisons use 30 matched pairs."),
        "The upper interval uses resampled seed pairs on fixed test rows. The lower interval also resamples "
        + ("whole test entities" if dataset == "adult" else "test rows") +
        " within group and outcome strata. Both intervals are pointwise and use 10,000 paired draws.",
        "Fixed marks one conditional value for two verified seed-invariant logistic paths. "
        + ("Forced marks guards required to copy the fallback because of limited validation support. " if
           any(r.reason == "Forced" for r in panel) else "")
        + "Equal interval bounds alone do not prove invariance.",
        "Guard[k] uses the saved choice between CEO(ADB) and RW-RF. The candidate requires at least k validation "
        "rows per group. A dash indicates an unavailable estimate or interval. Axis ranges vary by dataset and endpoint.",
    ]
    for j, line in enumerate(foot):
        label(26, bottom+32+j*35, line, 11.5, MUTED)
    ax.hlines(bottom+163, 26, width-26, colors=RULE, linewidth=.8)
    label(26, bottom+188, "B = baseline   ·   RW = reweighing   ·   LR = logistic regression   ·   RF = random forest   "
          "·   NN = neural-network control   ·   ADB = adversarial debiasing   ·   EG = Exponentiated Gradient", 11.5, MUTED)
    label(26, bottom+220, "CEO = calibrated equalized odds   ·   TO = threshold optimization   ·   RRS and URS sample "
          "training rows using reweighing and uniform probabilities, respectively, at sampler seed 5000.", 11.5, MUTED)
    return canvas.save()


def main(argv=None):
    from scripts.f1_tables import verified_reports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args(argv)
    verified_ledger(FROZEN, require_frozen=True)
    panels = collect(verified_reports(args.tables))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, panel in panels.items():
        target = args.output_dir / f"{dataset}-a-f1.png"
        atomic_write(target, draw(dataset, panel))
        print(target, flush=True)


if __name__ == "__main__":
    main()
