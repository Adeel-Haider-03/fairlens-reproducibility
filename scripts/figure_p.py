"""T4. Observed variation when prediction seeds change but fitted systems stay fixed."""
import argparse
from dataclasses import dataclass
from math import ceil, floor, isclose
from pathlib import Path
from statistics import mean, stdev

from scripts.experiment_p import SEEDS, SYSTEMS
from scripts.figure_c import INK, MUTED, RULE, TEAL, RUST, _Canvas
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


BA, GAP = HEADLINES


@dataclass(frozen=True)
class Spread:
    values: tuple
    average: float | None
    sd: float | None
    bounds: tuple | None


@dataclass(frozen=True)
class Record:
    completed: int
    vectors: int
    varying_rows: int | None
    invariant: bool
    constant: int
    near: int
    endpoints: dict


def _spread(entry, completed):
    """Check all planned positions and descriptive statistics on the original metric scale."""
    blocks = entry["block_values"]
    if set(blocks) != set(map(str, SEEDS)):
        raise ValueError("T4 must preserve all 30 prediction seed positions")
    values = tuple(blocks[str(s)] for s in SEEDS)
    valid = [v for v in values if v is not None]
    desc = entry["descriptives"]
    if ([s for s, v in zip(SEEDS, values) if v is not None] != completed
            or len(valid) != desc["completed"] or len(valid) != desc["metric_valid"]
            or any(not 0 <= v <= 1 for v in valid)):
        raise ValueError("T4 seed values disagree with the metric-valid predictions")
    average = mean(valid) if valid else None
    sd = stdev(valid) if len(valid) >= 2 else None
    bounds = [min(valid), max(valid)] if valid else None
    if desc["range"] != bounds:
        raise ValueError("T4 observed range disagrees with the prediction seeds")
    for observed, expected in ((entry["estimate"], average), (desc["mean"], average), (desc["sample_sd"], sd)):
        if ((expected is None) != (observed is None)
                or (expected is not None and not isclose(observed, expected, abs_tol=1e-12, rel_tol=0))):
            raise ValueError("T4 mean or sample SD disagrees with the prediction seeds")
    return Spread(tuple(100*v if v is not None else None for v in values),
                  100*average if average is not None else None, 100*sd if sd is not None else None,
                  tuple(100*v for v in bounds) if bounds else None)


def _record(row):
    account, stable = row["accounting"], row["stability"]
    seeds = row["completed_seeds"]
    n = len(seeds)
    if (account["planned"] != len(SEEDS) or account["completed"] != n
            or account["attempted"] != n + account["failed"]
            or account["attempted"] + account["blocked"] != len(SEEDS)
            or (not n and (account["failed_fits"], account["blocked"]) != (1, len(SEEDS)))
            or (n and account["failed_fits"])):
        raise ValueError("Inconsistent T4 failed fit or blocked prediction accounting")
    outcomes = {k: _spread(row["endpoints"][k], seeds) for k in HEADLINES}
    vectors = stable["distinct_decision_vectors"]
    changes = stable["rows_with_observed_decision_changes"]
    invariant = stable["prediction_seed_insensitivity_verified"]
    if (not (1 <= vectors <= n if n else vectors == 0)
            or any(len(set(v for v in data.values if v is not None)) > vectors for data in outcomes.values())
            or (n and (changes is None or changes < 0 or (changes == 0) != (vectors == 1)))
            or (invariant and (n != len(SEEDS) or vectors != 1))):
        raise ValueError("Inconsistent T4 decision-vector count or invariance claim")
    constant, near = (set(row["events"][k]["positive_seeds"])
                      for k in ("constant_predictions", "near_constant_predictions"))
    if not constant <= near <= set(seeds) or any(
            outcomes[BA].values[i] != 50 or outcomes[GAP].values[i] != 0
            for i, seed in enumerate(SEEDS) if seed in constant):
        raise ValueError("Inconsistent T4 constant-decision diagnostics")
    return Record(n, vectors, changes, invariant, len(constant), len(near), outcomes)


def collect(reports):
    expected = {"EG-LR", "EG-RF"} | {f"{m}({name})" for m in ("CEO", "TO")
                                     for name in ("B-LR", "RW-LR", "B-RF", "RW-RF", "NN", "ADB")}
    if set(SYSTEMS) != expected or tuple(SEEDS) != tuple(range(3000, 3030)):
        raise ValueError("Unexpected T4 analysis design")
    panels = {}
    for ds, report in reports:
        if ds in panels or report["dataset"] != ds or report["systems"].keys() != expected:
            raise ValueError("Repeated or incompatible T4 dataset or system inventory")
        panels[ds] = {name: _record(report["systems"][name]) for name in SYSTEMS}
    if panels.keys() != DATASET_NAMES.keys():
        raise ValueError("Missing T4 dataset")
    return panels


def _ticks(panel, key):
    """Use one percentage scale per dataset and endpoint across all 14 systems."""
    values = [v for r in panel.values() for v in r.endpoints[key].values if v is not None]
    low = min(values) if key == BA and values else 0
    high = max(values, default=100)
    for step in (1, 2, 2.5, 5, 10, 20):
        a, b = floor(low / step), ceil(high / step)
        if a == b:
            a, b = max(0, a-1), min(100, b+1)
        if b-a <= 6:
            return [i*step for i in range(a, b+1)]
    raise ValueError("T4 metric exceeds the percentage scale")


def _points(values, ticks, x, span, y):
    """Vertical offsets separate coincident seed values without moving them on the metric axis."""
    def pos(v):
        return x + span*(v-ticks[0])/(ticks[-1]-ticks[0])

    return [(pos(v), y+((i*11) % 30 - 14.5)*.54) for i, v in enumerate(values) if v is not None]


def draw(panels, *, dpi=175):
    from matplotlib.patches import Rectangle

    width, top, step, gap = 1875, 167, 31, 20
    panel_h = 56 + step*len(SYSTEMS)
    bottom = top + len(panels)*panel_h + (len(panels)-1)*gap
    canvas = _Canvas(width, bottom+150, dpi)
    ax, label = canvas.ax, canvas.label
    offsets = {BA: 375, GAP: 1130}
    span = 450
    label(26, 32, "How much do predictions vary when the fitted model stays fixed?", 19, bold=True)
    label(width-26, 32, "T4    /    EXPERIMENT P", 11, MUTED, bold=True, align="right")
    label(26, 69, "Prediction seeds 3000–3029 reuse one fit per system, with split s0 and training seed 1000. "
          "The test rows stay fixed within each dataset.", 11.5, MUTED)
    for x, text, color, marker in ((1365, "One prediction seed", TEAL, "o"), (1615, "Mean across seeds", INK, "D")):
        ax.plot(x, 69, marker=marker, markersize=6, color=color)
        label(x+16, 69, text, 11, color, bold=True)
    ax.hlines(96, 26, width-26, colors=RULE, linewidth=.9)
    for key, x in offsets.items():
        label(x, 124, HEADLINES[key], 15, bold=True)
        label(x+245, 125, "higher is better" if key == BA else "lower is better", 10.5, MUTED)
    label(26, 125, "System and prediction counts", 12, bold=True)

    y = top
    for ds, title in DATASET_NAMES.items():
        panel = panels[ds]
        limits = {k: _ticks(panel, k) for k in HEADLINES}
        ax.hlines(y-15, 26, width-26, colors=RULE, linewidth=.9)
        label(26, y+4, title, 13, bold=True)
        label(26, y+36, "System", 10, MUTED, bold=True)
        for x, text in ((172, "Seeds"), (242, "Vectors"), (316, "Rows")):
            label(x, y+36, text, 10, MUTED, bold=True, align="center")
        for key, x in offsets.items():
            ticks = limits[key]
            for i, tick in enumerate(ticks):
                dx = x + span*i/(len(ticks)-1)
                label(dx, y+36, f"{tick:g}%", 9.5, MUTED, align="center")
                ax.vlines(dx, y+56, y+panel_h, colors="#dee7eb", linewidth=.75)
            for dx, text in ((522, "Mean"), (586, "SD"), (662, "Min – max")):
                label(x+dx, y+36, text, 10, MUTED, bold=True, align="center" if dx == 662 else "right")
        y += 56
        for i, name in enumerate(SYSTEMS):
            row = panel[name]
            mid = y+step/2
            if i % 2:
                ax.add_patch(Rectangle((26, y), width-52, step, linewidth=0, facecolor="#f5f8f9", zorder=0))
            label(26, mid, name, 10)
            label(172, mid, str(row.completed), 10, MUTED if row.completed else RUST, align="center")
            if not row.completed:
                ax.add_patch(Rectangle((213, y), width-239, step, linewidth=0, facecolor="#f7ede6", zorder=2.1))
                label(232, mid, "One failed fit blocked all 30 prediction requests. No seed outcomes are available.",
                      10, RUST, bold=True)
                y += step
                continue
            mark = "†" if row.invariant else ""
            label(242, mid, f"{row.vectors}{mark}", 10, bold=row.vectors == 1, align="center")
            label(316, mid, f"{row.varying_rows:,}", 10, MUTED, align="center")
            for key, x in offsets.items():
                spread = row.endpoints[key]
                ticks = limits[key]
                points = _points(spread.values, ticks, x, span, mid)
                xs, ys = zip(*points)
                ax.scatter(xs, ys, color=TEAL, edgecolors="none", alpha=.57, s=10, zorder=2.1)
                mean_x = x+span*(spread.average-ticks[0])/(ticks[-1]-ticks[0])
                ax.plot(mean_x, mid, marker="D", color=INK, markeredgecolor="white", markeredgewidth=.55,
                        markersize=5.4, zorder=2.2)
                label(x+522, mid, f"{spread.average:.2f}", 10, bold=True, align="right")
                label(x+586, mid, "—" if spread.sd is None else f"{spread.sd:.2f}", 10, MUTED, align="right")
                lo, hi = spread.bounds
                label(x+662, mid, f"{lo:.2f} – {hi:.2f}", 9.5, MUTED, align="center")
            y += step
        y += gap

    rows = [r for panel in panels.values() for r in panel.values()]
    ax.hlines(bottom+9, 26, width-26, colors=RULE, linewidth=.9)
    label(26, bottom+33, "Means and observed ranges are percentages. Sample SD is in percentage points. "
          "Axes vary by dataset and endpoint. Vertical offsets separate dots for display. Some dots overlap.", 10.5, MUTED)
    invariant = ("† marks verified prediction-seed invariance." if any(r.invariant for r in rows)
                 else "Identical outputs across 30 seeds do not prove seed invariance.")
    label(26, bottom+62, "The Vectors column counts distinct sets of test decisions. The Rows column counts test "
          "observations whose decision changed across seeds. " + invariant, 10.5, MUTED)
    label(26, bottom+91, "EG is Exponentiated Gradient. CEO is calibrated equalized odds. TO is threshold optimization. "
          "Parentheses identify the fitted parent. B and RW denote baseline and reweighted training.", 10.5, MUTED)
    total, near = sum(r.completed for r in rows), sum(r.near for r in rows)
    note = (f"Of {total:,} completed runs, {near} had near-constant predictions, including "
            f"{sum(r.constant for r in rows)} with constant decisions." if near else
            f"None of the {total:,} completed runs had constant or near-constant predictions.")
    label(26, bottom+120, note + " In a near-constant run, the less frequent decision reaches fewer than 2% of "
          "test rows. T4 gives pointwise intervals for means.", 10.5, MUTED)
    return canvas.save()


def main(argv=None):
    from scripts.p_tables import verified_reports
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args(argv)
    verified_ledger(FROZEN, require_frozen=True)
    panels = collect(verified_reports(args.tables))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "experiment-p-spread.png"
    atomic_write(target, draw(panels))
    print(target, flush=True)


if __name__ == "__main__":
    main()
