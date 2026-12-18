"""Draw the Experiment A policy comparisons from the C7, S1 and S2 linked evidence."""
from hashlib import sha256
from io import BytesIO
import json
import re

from scripts.c7_predictions import THRESHOLDS
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.figure_d import _signed
from scripts.verify_analysis_snapshot import ROOT, FROZEN, verified_ledger


SERIES = (
    ("Main guard − raw CEO", "c7-guard-{}-ceo"),
    ("Main guard − forest", "c7-guard-{}-rw-rf"),
    ("LR guard − main guard", "s1-guard-{}"),
    ("Adaptive − raw CEO", "s2-adaptive-ceo"),
)


def read_row(folder, ds, comparison, registration):
    stem = f"{ds}-a-{comparison}"
    links = re.findall(r"\]\((" + re.escape(stem) + r"-[0-9a-f]{16}\.json)\)",
                       (folder / (stem + ".md")).read_text(encoding="utf-8"))
    if len(links) != 1:
        raise ValueError(f"Missing or ambiguous evidence link for {stem}")
    raw = (folder / links[0]).read_bytes()
    if links[0] != f"{stem}-{sha256(raw).hexdigest()[:16]}.json":
        raise ValueError(f"Evidence checksum mismatch for {stem}")
    report = json.loads(raw)
    account = report["accounting"]
    view = report["views"]["combined"]
    if (report["analysis_snapshot"] != registration["snapshot"] or account["manifest_id"] != registration["manifest_id"]
            or (report["experiment"], report["dataset"], report["split"], report["prediction_seed"]) != ("A", ds, "s0", 3000)
            or comparison != report["contrast"].lower() + "-" + report["family"]
            or view["matched_block_ids"] != account["paired_seeds"] or view["pairing"] != "matched"
            or view["replicates"] != 10_000 or view["seed"] != 4000):
        raise ValueError(f"Inconsistent comparison identity in {stem}")
    outcomes = []
    for key in HEADLINES:
        endpoint = view["endpoints"][key]
        if endpoint["interval"] is None or endpoint["valid_replicates"] != view["replicates"]:
            raise ValueError(f"{stem} {key} lacks an unconditional combined interval")
        outcomes.append(tuple(100 * x for x in (report["headline"][key]["estimate"], *endpoint["interval"])))
    # Policy attempt IDs differ across thresholds, even if their source attempts are identical.
    sources = tuple(tuple(sorted((i["training_seed"], i.get("selected_run_id", i["prediction_run_id"]))
                                 for i in account["inputs"] if i["system"] == report[side])) for side in ("left", "right"))
    return (account["split_sha256"], tuple(account["paired_seeds"]), sources, tuple(outcomes))


def collect(folder):
    _, registration = verified_ledger(FROZEN, require_frozen=True)
    rows = []
    for dataset, title in DATASET_NAMES.items():
        for label, template in SERIES:
            grouped = {}
            for threshold in (THRESHOLDS if "{}" in template else (50,)):
                key = read_row(folder, dataset, template.format(threshold), registration)
                grouped.setdefault(key, []).append(threshold)
            for (_, seeds, _, outcomes), thresholds in grouped.items():
                tau = "All" if tuple(thresholds) == THRESHOLDS else ", ".join(map(str, thresholds))
                rows.append((title, label, tau, len(seeds), outcomes))
    return rows


def draw(rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    h = 216 + 25 * len(rows) + 17 * len(DATASET_NAMES)
    fig = Figure(figsize=(13.8, h / 100), dpi=175, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1380), ylim=(h, 0))
    ax.axis("off")
    ink, muted, rule = "#142c3c", "#435c69", "#d4dee2"
    panels = [(707, 10, "Balanced accuracy", "Higher favors first", "#00695c", "o"),
              (1140, 40, "Equalized-odds gap", "Lower favors first", "#914618", "D")]

    def label(x, y, text, size=10, color=ink, weight="normal", align="left"):
        ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, va="center", ha=align)

    label(27, 31, "Validation policies on the same test split", 18, weight="bold")
    label(27, 60, "Experiment A   /   First system minus second, in percentage points. "
          "Points show paired means and lines show pointwise 95% combined bootstrap intervals.", 10, muted)
    for x, text in ((27, "Dataset"), (179, "Comparison"), (409, "Min. group"), (505, "Pairs")):
        label(x, 104, text, 9, muted, "bold", "center" if x > 300 else "left")
    for center, limit, title, direction, color, _ in panels:
        label(center, 91, title, 11, color, "bold", "center")
        label(center, 111, direction, 9, muted, align="center")
        label(center + 214, 104, "Change", 9, muted, "bold", "right")
        for tick in (-limit, -limit / 2, 0, limit / 2, limit):
            x = center + 145 * tick / limit
            ax.vlines(x, 125, h - 95, colors="#8095a0" if tick == 0 else "#e9eef0", linewidth=1 if tick == 0 else .6)
            label(x, h - 80, f"{tick:g}", 9, muted, align="center")
    y, previous = 121, None
    for dataset, comparison, threshold, n, values in rows:
        if dataset != previous:
            ax.hlines(y+4, 27, 1355, colors=rule, linewidth=.8)
            y += 17
            label(27, y+12, dataset, 10, weight="bold")
            previous = dataset
        y += 12
        label(179, y, comparison)
        label(409, y, threshold, align="center")
        label(505, y, str(n), align="center")
        for (center, scale, _, _, color, marker), (estimate, lo, hi) in zip(panels, values, strict=True):
            if max(abs(estimate), abs(lo), abs(hi)) > scale:
                raise ValueError("A plotted value exceeds its axis")
            mid, start, end = [center + 145 * v / scale for v in (estimate, lo, hi)]
            ax.hlines(y, start, end, color=color, linewidth=1.5)
            ax.vlines([start, end], y-3.6, y+3.6, color=color, linewidth=1.1)
            ax.plot(mid, y, marker=marker, markersize=5.1, color=color)
            label(center+214, y, _signed(estimate), 10, color, "bold", "right")
        y += 13
    label(27, h - 48, "The main guard falls back to a reweighted forest. The LR guard uses reweighted logistic regression. "
          "Raw CEO uses weighted calibrated equalized odds after adversarial debiasing.", 9, muted)
    label(27, h - 25, "All = validation group minimums of 0, 25, 50 and 100. Grouped thresholds select identical sources. "
          "The German adaptive policy always used the forest. One German raw CEO fit failed.", 9, muted)
    output = BytesIO()
    fig.savefig(output, format="png", dpi=175)
    return output.getvalue()


def main():
    rows = collect(ROOT / "paper/tables")
    target = ROOT / "paper/figures/experiment-a-policies.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, draw(rows))
    print(target)


if __name__ == "__main__":
    main()
