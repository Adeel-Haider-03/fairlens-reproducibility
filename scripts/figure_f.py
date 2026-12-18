"""Draw T7's two adversarial debiasing comparisons from verified Experiment F reports."""
import argparse
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from statistics import mean

from scripts.experiment_f import GRID, PRIMARY, SEEDS
from scripts.figure_c import INK, MUTED, RULE, TEAL, RUST, _Canvas, _number
from scripts.figure_d import _color
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


BA, GAP = HEADLINES
CONTROL, BASE = "adb-nn", "adb-primary"
HEADINGS = {CONTROL: "ADB − neural control at the same epoch count",
            BASE: "ADB − primary ADB (50 epochs, weight 0.1)"}


@dataclass(frozen=True)
class Pair:
    seeds: tuple
    constant: tuple
    outcomes: dict


def _arms(e, w, contrast):
    return f"ADB-{e}-{w}", f"NN-{e}" if contrast == CONTROL else PRIMARY


def _check_metric(metric, left, right, seeds):
    """Independently check the seed alignment, sign and support of each displayed estimate."""
    expected = {}
    for s in SEEDS:
        a, b = left[str(s)], right[str(s)]
        if any(v is not None and not 0 <= v <= 1 for v in (a, b)):
            raise ValueError("T7 arm metric outside the unit scale")
        expected[str(s)] = None if a is None or b is None else a-b
    valid = [v for v in expected.values() if v is not None]
    if (metric["block_values"] != expected
            or tuple(s for s in SEEDS if expected[str(s)] is not None) != seeds):
        raise ValueError("T7 differences disagree with the paired training seeds")
    estimate, interval = metric["estimate"], metric["interval"]
    if ((not seeds) != (estimate is None) or (seeds and not isclose(mean(valid), estimate, abs_tol=1e-12, rel_tol=0))
            or metric["valid_replicates"] != (10_000 if len(seeds) > 1 else 0)
            or (interval is None) != (len(seeds) < 2)):
        raise ValueError("T7 mean, interval or replicate count disagrees with matched runs")
    if interval is not None:
        lo, hi = interval
        if not min(valid)-1e-12 <= lo <= hi <= max(valid)+1e-12:
            raise ValueError("T7 interval is outside the observed differences")
        return 100*estimate, 100*lo, 100*hi
    return (None if estimate is None else 100*estimate), None, None


def _pair(row, systems):
    seeds = tuple(row["paired_seeds"])
    names = row["left"], row["right"]
    outcomes = {}
    for key in HEADLINES:
        a, b = (systems[n]["endpoints"][key]["block_values"] for n in names)
        outcomes[key] = _check_metric(row["endpoints"][key], a, b, seeds)
    counts = []
    for name in names:
        system = systems[name]
        flags = set(system["events"]["constant_predictions"]["positive_seeds"])
        if not flags <= set(SEEDS) or any(
                system["endpoints"][k]["block_values"][str(s)] != v
                for s in flags for k, v in ((BA, .5), (GAP, 0))):
            raise ValueError("T7 constant decisions disagree with arm metrics")
        counts.append(len(flags.intersection(seeds)))
    return Pair(seeds, tuple(counts), outcomes)


def collect(reports):
    """Keep the registered 8 + 7 comparisons. The primary row has no self-comparison."""
    expected = {(e, w, c) for e, w in GRID for c in HEADINGS if c != BASE or _arms(e, w, c)[0] != PRIMARY}
    if (tuple(GRID) != tuple((e, w) for e in (50, 150) for w in (.01, .1, .5, 1.))
            or PRIMARY != "ADB-50-0.1" or tuple(SEEDS) != tuple(range(1000, 1010))):
        raise ValueError("Unexpected T7 primary recipe or training grid")
    panels = {}
    for ds, report in reports:
        if ds in panels or ds != report["dataset"]:
            raise ValueError("Repeated or mismatched T7 dataset")
        panel = panels[ds] = {}
        for row in report["comparisons"]:
            if row["contrast"] not in HEADINGS:
                continue
            key = row["epochs"], row["weight"], row["contrast"]
            if key not in expected or key in panel or _arms(*key) != (row["left"], row["right"]):
                raise ValueError(f"Invalid T7 comparison for {ds} {key}")
            panel[key] = _pair(row, report["systems"])
        if panel.keys() != expected:
            raise ValueError("Missing T7 comparison")
    if panels.keys() != DATASET_NAMES.keys():
        raise ValueError("Expected all four T7 datasets")
    return panels


def _limit(panel, key):
    peak = max((abs(v) for pair in panel.values()
                for v in pair.outcomes[key] if v is not None), default=0)
    return next(x for x in (1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100) if x >= peak)


def draw(panels, *, dpi=175):
    from matplotlib.patches import Rectangle

    has_constants = any(any(p.constant) for panel in panels.values() for p in panel.values())
    partial = any(len(p.seeds) < len(SEEDS) for panel in panels.values() for p in panel.values())
    counts = 54 if partial or has_constants else 0
    stride = 848 + counts
    step, top, divider, gap = 34, 226, 8, 55
    width = 350 + 2*stride
    bottom = top + 4*(8*step+divider) + 3*gap
    canvas = _Canvas(width, bottom+134, dpi)
    ax, label = canvas.ax, canvas.label
    centers, radius = {BA: 116+counts, GAP: 536+counts}, 92
    offsets = {CONTROL: 322, BASE: 322+stride}
    label(26, 33, "Adversarial debiasing across eight training settings", 19, bold=True)
    label(width-26, 33, "T7    /    EXPERIMENT F", 11, MUTED, bold=True, align="right")
    label(26, 69, "The neural control uses the same network and training duration with debiasing disabled. "
          "We also compare each alternative with the prespecified adversarial debiasing (ADB) recipe.", 11.5, MUTED)
    label(26, 98, "Dots show paired mean differences in percentage points. Lines show pointwise 95% bootstrap intervals.",
          11.5, MUTED)
    for x, text, color in ((width-575, "Favors the listed ADB", TEAL), (width-300, "Favors the comparator", RUST)):
        ax.plot(x, 98, marker="o", color=color, markersize=7)
        label(x+15, 98, text, 11, color, bold=True)
    ax.hlines(120, 26, width-26, colors=RULE, linewidth=.9)
    label(26, 175, "Dataset", 10.5, MUTED, bold=True)
    for contrast, x in offsets.items():
        ax.vlines(x, 130, bottom, colors=RULE, linewidth=.8)
        label(x+stride/2, 146, HEADINGS[contrast], 13, bold=True, align="center")
        for key, heading in HEADLINES.items():
            center = x + centers[key]
            label(center+96, 175, heading, 10.5, bold=True, align="center")

    y = top
    for ds, title in DATASET_NAMES.items():
        limits = {key: _limit(panels[ds], key) for key in HEADLINES}
        ax.hlines(y-34, 26, width-26, colors=RULE, linewidth=.9)
        label(26, y-16, title, 11, bold=True)
        for x, text in ((211, "Epochs"), (284, "Weight")):
            label(x, y-16, text, 10, MUTED, bold=True, align="center")
        for x in offsets.values():
            if counts:
                label(x+28, y-16, "Pairs", 10, MUTED, bold=True, align="center")
            for key, rel in centers.items():
                center = x+rel
                label(center+171, y-16, "Mean", 9.5, MUTED, bold=True, align="right")
                label(center+243, y-16, "95% interval", 9.5, MUTED, bold=True, align="center")
                for f in (-1, -.5, 0, .5, 1):
                    dx = center + f*radius
                    tick = f"{f*limits[key]:+g}".replace("-", "−") if f else "0"
                    label(dx, y-16, tick, 9.5, MUTED, align="center")
                    ax.vlines(dx, y, y+8*step+divider, colors="#e1e9ec" if f else "#8298a3", linewidth=.7)
        for idx, (e, w) in enumerate(GRID):
            if idx == 4:
                ax.hlines(y+divider/2, 177, width-26, colors=RULE, linewidth=.6)
                y += divider
            primary = _arms(e, w, CONTROL)[0] == PRIMARY
            mid = y+step/2
            if primary:
                ax.add_patch(Rectangle((26, y), width-52, step, facecolor="#e9f1f8", linewidth=0, zorder=0))
                label(26, mid, "Primary", 10, "#215080", bold=True)
            label(211, mid, str(e), 10.5, bold=primary, align="center")
            label(284, mid, str(w), 10.5, bold=primary, align="center")
            for contrast, x in offsets.items():
                if primary and contrast == BASE:
                    ax.add_patch(Rectangle((x+1, y), stride-1, step, facecolor="#e9f1f8", linewidth=0, zorder=2.1))
                    label(x+stride/2, mid, "Reference setting", 10, "#215080", bold=True, align="center")
                    continue
                pair = panels[ds][e, w, contrast]
                n = len(pair.seeds)
                if counts:
                    mark = "‡" if any(pair.constant) else ""
                    label(x+28, mid, f"{n}{mark}", 10.5, MUTED if n == 10 else INK, bold=n < 10, align="center")
                for key, rel in centers.items():
                    v, lo, hi = pair.outcomes[key]
                    center, scale = x + rel, radius/limits[key]
                    color = _color(v, key)
                    label(center+171, mid, _number(v, signed=True), 10.5, color, bold=True, align="right")
                    interval = "—" if lo is None else f"[{_number(lo, True)}, {_number(hi, True)}]"
                    label(center+243, mid, interval, 9.3, MUTED, align="center")
                    if v is None:
                        continue
                    if lo is not None:
                        low, high = center+scale*lo, center+scale*hi
                        ax.hlines(mid, low, high, colors=color, linewidth=1.45)
                        ax.vlines([low, high], mid-3, mid+3, colors=color, linewidth=1.1)
                    ax.plot(center+scale*v, mid, marker="o", markersize=5, color=color)
            y += step
        y += gap

    ax.hlines(bottom+11, 26, width-26, colors=RULE, linewidth=.9)
    label(26, bottom+36, "Weight is the adversary loss weight. The shaded rows use the prespecified primary recipe. "
          "Higher balanced accuracy and a lower equalized-odds gap favor the ADB setting listed on the left.", 10.5, MUTED)
    support = ("Pairs count matched training seeds out of ten (1000–1009)." if counts
               else "Each comparison uses all ten matched training seeds (1000–1009).")
    label(26, bottom+66, support + " Intervals use 10,000 paired draws with test split s0 and prediction seed 3000 "
          "held fixed. Axis ranges vary by dataset and outcome.",
          10.5, MUTED)
    note = ("‡ One or both systems made constant predictions for at least one matched seed. "
            "Constant decisions yield 50% balanced accuracy and zero gap on these test sets." if has_constants else
            "No compared run made a constant decision. The intervals describe training-seed variation on the fixed "
            "test rows. They have no simultaneous coverage guarantee across settings.")
    label(26, bottom+96, note, 10.5, MUTED)
    return canvas.save()


def main(argv=None):
    from scripts.f_tables import verified_reports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args(argv)
    verified_ledger(FROZEN, require_frozen=True)
    panels = collect(verified_reports(args.tables))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "experiment-f-sensitivity.png"
    atomic_write(target, draw(panels))
    print(target, flush=True)


if __name__ == "__main__":
    main()
