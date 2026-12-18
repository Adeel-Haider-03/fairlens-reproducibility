"""F5. Compare individual systems and method contrasts across the 2 × 2 design."""
import argparse
import csv
from dataclasses import dataclass
from io import StringIO
from math import ceil, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

from scripts.experiment_d import EDGES, PAIRS, REFERENCE, SPLITS as SEEDS, SYSTEMS
from scripts.figure_c import _Canvas, _shade
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


CONDITIONS = {"onehot-out": "One-hot   /   A excluded", "ordinal-in": "Ordinal   /   A included",
              "ordinal-out": "Ordinal   /   A excluded"}
SPLITS = tuple(f"s{i}" for i in range(10))
BA, GAP = HEADLINES
INK, MUTED, RULE = "#142c3c", "#435c69", "#c2d0d4"
TEAL, RUST = "#006759", "#a1430c"


@dataclass(frozen=True)
class Change:
    splits: tuple
    estimate: float | None
    bounds: tuple | None


def _change(row):
    """Validate the matched support and subtraction before converting to percentage points."""
    blocks = {s: float(row[s]) for s in SPLITS if row[s]}
    n = len(blocks)
    if (int(row["planned"]) != 10 or int(row["completed"]) != n or int(row["metric_valid"]) != n
            or int(row["completed_metric_undefined"]) or row["valid_only"].lower() != str(n < 10).lower()
            or any(not isfinite(v) or abs(v) > 2 for v in blocks.values())):
        raise ValueError("F5 requires all metric-valid matched splits for both co-primary endpoints")
    if (int(row["valid_replicates"]) != (10_000 if n > 1 else 0) or int(row["undefined_replicates"])
            or row["valid_only_lower_95"] or row["valid_only_upper_95"]
            or (n < 2 and (row["lower_95"] or row["upper_95"]))):
        raise ValueError("Unexpected F5 interval coverage or draw count")
    if not n:
        if any(row[k] for k in ("condition_mean_matched", "reference_mean_matched", "estimate")):
            raise ValueError("No paired splits for F5 estimate")
        return Change((), None, None)
    value = float(row["estimate"])
    paired = float(row["condition_mean_matched"]) - float(row["reference_mean_matched"])
    if not all(isclose(value, v, abs_tol=1e-12, rel_tol=0) for v in (mean(blocks.values()), paired)):
        raise ValueError("F5 requires alternative minus reference on the same splits")
    interval = None
    if n > 1:
        lo, hi = float(row["lower_95"]), float(row["upper_95"])
        if not min(blocks.values()) - 1e-12 <= lo <= hi <= max(blocks.values()) + 1e-12:
            raise ValueError("Invalid F5 bootstrap interval")
        interval = (100 * lo, 100 * hi)
    return Change(tuple(s for s, label in zip(SEEDS, SPLITS) if label in blocks), 100 * value, interval)


def collect(tsv):
    """Require one co-primary pair per dataset, comparison and alternative."""
    panels = {ds: {} for ds in DATASET_NAMES}
    for row in csv.DictReader(StringIO(tsv), delimiter="\t"):
        ds, condition, endpoint = row["dataset"], row["condition"], row["endpoint"]
        pair = row["contrast"], row["tag"]
        key = pair, condition, endpoint
        if (ds not in panels or row["kind"] != "did" or row["reference"] != REFERENCE
                or PAIRS.get(pair) != (row["left"], row["right"]) or condition not in CONDITIONS
                or endpoint not in HEADLINES or key in panels[ds]):
            raise ValueError(f"Duplicate or incompatible F5 entry for {ds} {key}")
        panels[ds][key] = _change(row)
    for ds, panel in panels.items():
        if len(PAIRS) != 39 or len(panel) != 39 * 3 * 2:
            raise ValueError(f"Incomplete F5 comparison inventory for {ds}")
        for pair in PAIRS:
            for k in CONDITIONS:
                if panel[pair, k, BA].splits != panel[pair, k, GAP].splits:
                    raise ValueError(f"Different F5 matched splits for {ds} {pair} {k}")
    return panels


def _limit(panel, endpoint):
    """Use the same symmetric axis for a metric across the three alternatives."""
    peak = max((abs(v) for (_, _, k), c in panel.items() if k == endpoint and c.estimate is not None
                for v in (c.estimate, *(c.bounds or ()))), default=0)
    return next(x for x in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200)
                if x >= peak)


def _color(value, endpoint):
    if value is None or abs(value) < .0005:
        return MUTED
    return TEAL if (value > 0) == (endpoint == BA) else RUST


def _signed(value):
    """Match figure_c: three decimals below 0.005 and an unsigned 0.00 below 0.0005."""
    if value is None:
        return "—"
    if abs(value) < .0005:
        return "0.00"
    return format(value, "+.2f" if abs(value) >= .005 else "+.3f").replace("-", "−")


def collect_edges(reports):
    """Check all four changes per system against the underlying split values."""
    panels, constants = {}, {}
    for ds, report in reports:
        if ds in panels or ds != report["dataset"]:
            raise ValueError("Repeated or mismatched F5 dataset")
        panel = panels[ds] = {}
        flags = constants[ds] = {}
        for c, data in report["conditions"].items():
            for name, system in data["systems"].items():
                flags[c, name] = set(system["events"]["constant_predictions"]["positive_splits"])
                for s in flags[c, name]:
                    if s not in system["completed_splits"] or any(
                            system["endpoints"][k]["block_values"][str(s)] != v for k, v in ((BA, .5), (GAP, 0))):
                        raise ValueError("F5 constant decision disagrees with its metrics")
        for row in report["edges"]:
            edge = row["condition"], row["reference"]
            name = row["left"]
            if name not in SYSTEMS or edge not in EDGES or (name, edge, BA) in panel:
                raise ValueError("Unknown or repeated F5 system edge")
            a, b = (report["conditions"][k]["systems"][name] for k in edge)
            paired = sorted(set(a["completed_splits"]) & set(b["completed_splits"]))
            if row["paired_splits"] != paired or not set(paired) <= set(SEEDS):
                raise ValueError("Inconsistent F5 edge support")
            constant = any(flags[k, name].intersection(paired) for k in edge)
            for endpoint in HEADLINES:
                metric = row["endpoints"][endpoint]
                x, y = (r["endpoints"][endpoint]["block_values"] for r in (a, b))
                expected = {str(s): x[str(s)] - y[str(s)] if s in paired else None for s in SEEDS}
                value = metric["estimate"]
                if (metric["block_values"] != expected or (value is None) != (not paired)
                        or (paired and not isclose(value, mean(expected[str(s)] for s in paired),
                                                   abs_tol=1e-12, rel_tol=0))):
                    raise ValueError("F5 edge differs from the paired system results")
                panel[name, edge, endpoint] = (None if value is None else 100 * value, len(paired), constant)
        if len(panel) != 32 * 4 * 2:
            raise ValueError("Expected 128 F5 system edges for both endpoints")
    if panels.keys() != DATASET_NAMES.keys():
        raise ValueError("Missing F5 dataset")
    return panels, constants


def draw_edges(panels, *, dpi=175):
    """Keep a common percentage-point scale across all datasets for each endpoint."""
    cell, step, top = 68, 39, 260
    stride = 4 * cell + 9
    offsets = {BA: 162, GAP: 162 + 4*stride + 20}
    width = offsets[GAP] + 4*stride + 20
    sections = ("ADB", "EG-LR", "CEO(B-LR)", "Guard[0]")
    height = top + step*len(SYSTEMS) + 10*len(sections) + 130
    canvas = _Canvas(width, height, dpi)
    label = canvas.label
    label(26, 34, "What changes when we remove the protected attribute or switch to ordinal encoding?", 20, bold=True)
    label(width-26, 34, "F5    /    EXPERIMENT D", 12, MUTED, bold=True, align="right")
    label(26, 72, "Each cell shows the mean change in percentage points for one system on matched splits. "
          "Teal marks higher balanced accuracy or a smaller equalized-odds gap. Rust marks the reverse.", 12, MUTED)
    canvas.ax.hlines(98, 26, width-26, colors=RULE, linewidth=.9)
    label(26, top-20, "System", 11, MUTED, bold=True)
    limits = {}

    def shade(v, k):
        if v is None:
            return "#dce2e6", MUTED
        return _shade(_color(v, k), sqrt(abs(v) / limits[k]))

    headers = {("onehot-out", "onehot-in"): "One-hot", ("ordinal-out", "ordinal-in"): "Ordinal",
               ("ordinal-in", "onehot-in"): "A in", ("ordinal-out", "onehot-out"): "A out"}
    if tuple(headers) != EDGES:
        raise ValueError("Unexpected F5 edge order")
    for key, x in offsets.items():
        peak = max((abs(v) for panel in panels.values() for (_, _, k), (v, _, _) in panel.items()
                    if v is not None and k == key), default=0)
        limit = limits[key] = max(1, ceil(peak))
        label(x, 130, HEADLINES[key], 16, bold=True)
        for j, fraction in enumerate((-1, -.25, -.05, 0, .05, .25, 1)):
            value = fraction * limit
            canvas.cell(x+4*stride-9-(7-j)*72, 114, 72, 32, _signed(value), shade(value, key), 10.5)
        for i, ds in enumerate(DATASET_NAMES.values()):
            dx = x + i*stride
            label(dx + 2*cell, 174, ds, 12.5, bold=True, align="center")
            for j, title in enumerate(("Exclude A", "Use ordinal")):
                base = dx + j*2*cell
                label(base+cell, 206, title, 10.5, bold=True, align="center")
                canvas.ax.hlines(221, base+4, base+2*cell-4, colors=RULE, linewidth=1)
            for j, edge in enumerate(EDGES):
                label(dx+(j+.5)*cell, top-20, headers[edge], 10, MUTED, align="center")
    y = top
    for name in SYSTEMS:
        if name in sections:
            canvas.ax.hlines(y+4, 26, width-26, colors=RULE, linewidth=.75)
            y += 10
        label(26, y+step/2, name, 10.5)
        for key, x in offsets.items():
            for i, ds in enumerate(DATASET_NAMES):
                for j, edge in enumerate(EDGES):
                    v, n, constant = panels[ds][name, edge, key]
                    text = _signed(v) + ("‡" if constant else "")
                    if 0 < n < 10:
                        text += f"\n(n={n})"
                    canvas.cell(x+i*stride+j*cell, y, cell, step, text, shade(v, key), 9.5 if n < 10 else 10)
        y += step
    canvas.ax.hlines(y+9, 26, width-26, colors=RULE, linewidth=.9)
    label(26, y+36, "Exclude A compares exclusion minus inclusion of the protected attribute in the predictors, "
          "holding encoding fixed. Use ordinal compares ordinal minus one-hot, holding inclusion or exclusion fixed.",
          11.5, MUTED)
    label(26, y+69, "‡ At least one matched split had constant predictions under one or both conditions. "
          "A constant decision gives 50% balanced accuracy and zero equalized-odds gap on these test sets.",
          11.5, MUTED)
    label(26, y+102, "Each cell uses ten overlapping splits unless a smaller count is shown. A dash means no matched split. "
          "0.00 can mark a change smaller than 0.0005 points. The square-root color scales are shared across datasets for each endpoint.",
          11.5, MUTED)
    return canvas.save()


def _flagged(flags, systems, condition, splits):
    return any(flags[k, name].intersection(splits) for k in (condition, REFERENCE) for name in systems)


def draw(dataset, panel, flags, *, dpi=175):
    from matplotlib.patches import Rectangle

    width, stride, start = 1935, 540, 292
    step, gap, top = 32, 10, 219
    bottom = top + len(PAIRS) * step + gap * 6
    height = bottom + 154 + (30 if any(flags.values()) else 0)
    canvas = _Canvas(width, height, dpi)
    ax, label = canvas.ax, canvas.label

    def rule(y):
        ax.hlines(y, 26, width - 26, colors=RULE, linewidth=.8)

    label(26, 33, f"{DATASET_NAMES[dataset]}   /   How encoding and protected-feature access change method comparisons",
          18, bold=True)
    label(width-26, 33, "F5    /    EXPERIMENT D", 11, MUTED, bold=True, align="right")
    label(26, 69, "Each row compares two systems. We subtract the reference contrast (one-hot with A included) "
          "from each alternative contrast on the same splits.", 11.5, MUTED)
    label(26, 97, "Dots show mean changes in percentage points. Lines show pointwise 95% paired bootstrap intervals.",
          11, MUTED)
    for x, text, color in ((1258, "Shift toward first system", TEAL), (1570, "Shift toward second system", RUST)):
        ax.plot(x, 84, "o", color=color, markersize=7)
        label(x+16, 84, text, 11, color, bold=True)
    rule(120)
    label(26, 195, "ID", 10, MUTED, bold=True)
    label(67, 195, "First − second", 10, MUTED, bold=True)
    limits = {k: _limit(panel, k) for k in HEADLINES}
    centers, radius = {BA: 143, GAP: 383}, 74
    for i, title in enumerate(CONDITIONS.values()):
        x = start + stride * i
        label(x + 270, 145, title, 13, bold=True, align="center")
        label(x + 25, 195, "Splits", 9.5, MUTED, bold=True, align="center")
        ax.vlines(x, 128, bottom, colors=RULE, linewidth=.8)
        for key, heading in HEADLINES.items():
            center = x + centers[key]
            label(center + 32, 175, heading, 10.5, bold=True, align="center")
            label(center + 143, 201, "Mean", 9.5, MUTED, bold=True, align="right")
            for t in (-1, 0, 1):
                pos = center + radius*t
                tick = f"{t*limits[key]:+d}".replace("-", "−") if t else "0"
                for y in (201, bottom + 18):
                    label(pos, y, tick, 9.5, MUTED, align="center")
                ax.vlines(pos, top, bottom, colors="#e1e9ec" if t else "#8298a3", linewidth=.7)
    y, previous = top, None
    rule(y-3)
    for idx, (pair, systems) in enumerate(PAIRS.items()):
        if pair[0] != previous:
            if previous is not None:
                rule(y + gap/2)
                y += gap
            label(26, y+step/2, pair[0], 10, bold=True)
            previous = pair[0]
        if idx % 2:
            ax.add_patch(Rectangle((26, y), width-52, step, facecolor="#f5f8f9", linewidth=0, zorder=0))
        mid = y+step/2
        label(67, mid, " − ".join(systems))
        for i, condition in enumerate(CONDITIONS):
            x = start + stride * i
            splits = panel[pair, condition, BA].splits
            n = len(splits)
            mark = "‡" if _flagged(flags, systems, condition, splits) else ""
            label(x+25, mid, f"{n}{mark}", 10, INK if n < 10 else MUTED, bold=n < 10, align="center")
            for key in HEADLINES:
                center, scale = x + centers[key], radius/limits[key]
                c = panel[pair, condition, key]
                color = _color(c.estimate, key)
                label(center+143, mid, _signed(c.estimate), 10, color, bold=True, align="right")
                if c.estimate is None:
                    continue
                if c.bounds is not None:
                    lo, hi = (center + scale*v for v in c.bounds)
                    ax.hlines(mid, lo, hi, colors=color, linewidth=1.3)
                    ax.vlines([lo, hi], mid-3, mid+3, colors=color, linewidth=1)
                ax.plot(center + scale*c.estimate, mid, marker="o", markersize=5, color=color)
        y += step
    rule(bottom + 38)
    label(26, bottom+62, "A is the protected attribute. Exclusion removes it from the predictors only. "
          "A rise in the balanced accuracy contrast or a fall in the gap contrast shifts the comparison toward "
          "the first system. The ordering can stay the same.", 10.5, MUTED)
    label(26, bottom+92, "Each estimate uses the splits out of ten on which both systems produced predictions in both conditions. "
          "One split gives a point alone. A dash indicates no matched split.",
          10.5, MUTED)
    label(26, bottom+122, "Test sets overlap. Training seed 1000 and prediction seed 3000 are fixed. "
          "Each axis covers all three alternatives for this dataset and endpoint. 0.00 can mark a change smaller than 0.0005 points.",
          10.5, MUTED)
    if any(flags.values()):
        label(26, bottom+152, "‡ At least one system made constant predictions on a matched split under the reference "
              "or alternative condition. A constant decision gives 50% balanced accuracy and zero equalized-odds gap "
              "on these test sets.", 10.5, MUTED)
    return canvas.save()


def main(argv=None):
    from scripts.d_tables import verified_primary, verified_reports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args(argv)
    verified_ledger(FROZEN, require_frozen=True)
    panels = collect(verified_primary(args.tables))
    edges, constants = collect_edges(verified_reports(args.tables))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "experiment-d-edges.png"
    atomic_write(target, draw_edges(edges))
    print(target, flush=True)
    for ds, panel in panels.items():
        target = args.output_dir / f"{ds}-d-changes.png"
        atomic_write(target, draw(ds, panel, constants[ds]))
        print(target, flush=True)


if __name__ == "__main__":
    main()
