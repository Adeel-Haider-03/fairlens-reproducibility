"""Draw F2 from the four linked Experiment B reports. Never read predictions or fit models."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
import re
from statistics import mean

from scripts.reliability_a import TAGS
from scripts.reproduce import DATASET_NAMES, HEADLINES, arm_labels, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


SPLITS = tuple(range(2000, 2010))
MAIN = {(c, tag): arm_labels(c, tag)[0] for c, tags in TAGS.items() for tag in tags}
INK, MUTED, RULE = "#142c3c", "#435c69", "#c2d0d4"
FAVOR, OTHER, NEUTRAL = "#006759", "#a1430c", "#f3f6f7"
# Same scales in all four panels. A smaller gap favors the first system.
SCALES = (20, 60)


def _endpoint(entry, paired):
    blocks = entry["block_values"]
    if set(blocks) != {str(s) for s in SPLITS}:
        raise ValueError("Expected all ten split positions in F2 evidence")
    values = tuple(blocks[str(s)] for s in SPLITS)
    valid = [v for v in values if v is not None]
    if ([s for s, v in zip(SPLITS, values) if v is not None] != paired
            or any(not isfinite(v) or abs(v) > 1 for v in valid)
            or not valid or not isclose(entry["estimate"], mean(valid), abs_tol=1e-12, rel_tol=0)
            or entry["valid_replicates"] != 10_000):
        raise ValueError("F2 co-primary data disagree with paired splits, means or draw counts")
    return tuple(None if v is None else v * 100 for v in (*values, entry["estimate"]))


def collect(report, dataset, registration):
    if (report["analysis_snapshot"] != registration["snapshot"] or report["manifest_id"] != registration["manifest_id"]
            or (report["experiment"], report["dataset"], report["training_seed"], report["prediction_seed"])
            != ("B", dataset, 1000, 3000) or report["split_seeds"] != list(SPLITS)
            or report["resampling_unit"] != "split"):
        raise ValueError(f"Inconsistent F2 experiment identity for {dataset}")
    rows = {}
    for row in report["comparisons"]:
        if row["contrast"] in ("S1", "S2"):
            continue
        key = row["contrast"], row["tag"]
        if (key in rows or MAIN.get(key) != (row["left"], row["right"]) or row["pairing"] != "matched"):
            raise ValueError(f"Duplicate or mismatched F2 contrast for {dataset} {key}")
        paired = row["paired_splits"]
        if (set(row["excluded"]) != {str(s) for s in SPLITS if s not in paired}
                or row["valid_only_due_to_run_failures"] != (len(paired) < len(SPLITS))):
            raise ValueError(f"Inconsistent F2 split exclusions for {dataset} {key}")
        values = tuple(_endpoint(row["endpoints"][name], paired) for name in HEADLINES)
        rows[key] = (row["contrast"], f"{row['left']} − {row['right']}", len(paired), values)
    if len(rows) != 39 or rows.keys() != MAIN.keys():
        raise ValueError(f"{dataset} does not contain all 39 F2 comparisons")
    return [rows[k] for k in MAIN]


def read_rows(folder, dataset, registration):
    stem = f"{dataset}-b"
    md = (folder / f"{stem}.md").read_text("utf-8")
    links = set(re.findall(r"\]\((" + re.escape(stem) + r"-[0-9a-f]{16}\.json)\)", md))
    if len(links) != 1:
        raise ValueError(f"Missing or ambiguous F2 evidence link for {dataset}")
    name, = links
    content = (folder / name).read_bytes()
    if name != f"{stem}-{sha256(content).hexdigest()[:16]}.json":
        raise ValueError(f"F2 evidence checksum mismatch for {dataset}")
    return collect(json.loads(content), dataset, registration)


def _shade(value, column):
    """Symmetric square-root color scale to keep small values legible alongside extremes."""
    if value is None:
        return "#dce2e6", "#526574"
    if abs(value) > SCALES[column]:
        raise ValueError("A split difference exceeds the shared F2 color scale")
    t = sqrt(abs(value) / SCALES[column])
    hue = FAVOR if (value > 0) == (column == 0) else OTHER
    rgb = tuple((1-t) * int(NEUTRAL[i:i+2], 16) + t * int(hue[i:i+2], 16) for i in (1, 3, 5))
    color = tuple(v / 255 for v in rgb)
    luminance = sum(w * ((c + .055) / 1.055) ** 2.4 for w, c in zip((.2126, .7152, .0722), color))
    return color, ("white" if luminance < .18 else ("black" if luminance < .30 else INK))


def _signed(value):
    if value is None:
        return "—"
    if abs(value) < .0005:
        return "0"
    return format(value, "+.2f" if abs(value) >= .005 else "+.3f").replace("-", "−")


def draw(dataset, rows, *, dpi=175):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    width, step, cell, top = 1750, 29, 60, 185
    height = top + step * len(rows) + 9 * (len(TAGS) - 1) + 108
    fig = Figure(figsize=(width / 100, height / 100), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, text, size=10, color=INK, weight="normal", align="left"):
        ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, va="center", ha=align)

    def box(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, linewidth=0))

    panels = (350, 1054)
    label(26, 32, f"{DATASET_NAMES[dataset]}   /   Paired differences across ten splits", 19, weight="bold")
    label(width - 27, 32, "F2    /    EXPERIMENT B", 11, MUTED, "bold", "right")
    label(26, 65, "Each cell shows the first system minus the second, in percentage points. "
          "Means use the available matched splits.", 11, MUTED)
    for x, text, color in ((1300, "Favors first", FAVOR), (1445, "Favors second", OTHER), (1605, "No pair", "#dce2e6")):
        box(x, 56, 18, 18, color)
        label(x+25, 65, text, 10, MUTED)
    ax.hlines(89, 26, width-26, color=RULE, linewidth=.9)
    for i, (x, heading, direction) in enumerate(zip(panels, HEADLINES.values(), ("higher is better", "lower is better"))):
        label(x, 121, heading, 13, weight="bold")
        label(x, 143, direction, 10, MUTED)
        for j, fraction in enumerate((-1, -.25, -.05, 0, .05, .25, 1)):
            v = SCALES[i] * fraction
            color, fg = _shade(v, i)
            pos = x + 234 + 62*j
            box(pos, 115, 61, 28, color)
            label(pos+30, 129, (f"{v:+g}".replace("-", "−") if v else "0"), 9.5, fg, align="center")
        for s in range(10):
            label(x+(s+.5)*cell, 167, f"s{s}", 10, MUTED, "bold", "center")
        label(x+637, 167, "Mean", 10, INK, "bold", "center")
    label(26, 167, "ID", 10, MUTED, "bold")
    label(70, 167, "Comparison", 10, MUTED, "bold")
    label(315, 167, "Pairs", 10, MUTED, "bold", "center")

    y, previous = top, None
    for contrast, pair, n, outcomes in rows:
        if contrast != previous:
            if previous is not None:
                ax.hlines(y+4, 26, width-26, color=RULE, linewidth=.65)
                y += 9
            label(26, y+step/2, contrast, 10, INK, "bold")
            previous = contrast
        label(70, y+step/2, pair, 10)
        label(315, y+step/2, str(n), 10, OTHER if n < 10 else MUTED,
              "bold" if n < 10 else "normal", "center")
        for i, (x, values) in enumerate(zip(panels, outcomes, strict=True)):
            for s, value in enumerate(values[:10]):
                color, fg = _shade(value, i)
                box(x+s*cell, y, cell-1, step-1, color)
                label(x+(s+.5)*cell, y+step/2, _signed(value), 9.3, fg, align="center")
            label(x+637, y+step/2, _signed(values[10]), 10, INK, "bold", "center")
        y += step
    ax.hlines(y+5, 26, width-26, color=RULE, linewidth=.9)
    label(26, y+31, "Training seed 1000 and prediction seed 3000 are fixed. The ten test sets overlap. "
          "Differences describe this dataset and its partition mechanism.", 10, MUTED)
    label(26, y+56, "A dash marks a failed or blocked pair. Means with fewer than ten pairs use only completed splits. "
          "Guard thresholds reuse the same predictions when they select the same source.", 10, MUTED)
    label(26, y+81, "The square-root color scales are fixed across datasets for each endpoint. "
          "A 0 can be a difference smaller than 0.0005 points. The linked tables give pointwise 95% intervals.", 10, MUTED)
    output = BytesIO()
    fig.savefig(output, format="png", dpi=dpi)
    return output.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    args = parser.parse_args(argv)
    _, registration = verified_ledger(FROZEN, require_frozen=True)
    panels = {ds: read_rows(args.tables, ds, registration) for ds in DATASET_NAMES}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset, rows in panels.items():
        target = args.output_dir / f"{dataset}-b-splits.png"
        atomic_write(target, draw(dataset, rows))
        print(target, flush=True)


if __name__ == "__main__":
    main()
