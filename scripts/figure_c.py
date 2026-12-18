"""F3. Read the checked Experiment C evidence and draw split-by-seed panels and variance estimates."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, isclose, isfinite, log10, sqrt
from pathlib import Path
import re
from statistics import mean, stdev

from scripts.c_statistics import RESIDUAL, SEEDS, SPLITS
from scripts.experiment_c import PAIRS, SYSTEMS
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


KEYS = {k: k[0] if k[0] == "C2" else "-".join(k) for k in PAIRS}
LABELS = {**{n: n for n in SYSTEMS}, **{KEYS[k]: " − ".join(v) for k, v in PAIRS.items()}}
DEFAULT = ("C1-RF", "C2")
PARTS = ("split", "seed", "residual")
INK, MUTED, RULE = "#142c3c", "#435c69", "#c2d0d4"
TEAL, RUST, BLUE = "#006759", "#a1430c", "#215080"
ABSENT = "#dce2e6", "#526574"


@dataclass(frozen=True)
class Panel:
    cells: tuple
    means: tuple
    sds: tuple
    count: int
    raw: tuple | None


def _check(value, expected):
    if expected is None:
        if value is not None:
            raise ValueError("F3 summary should be undefined")
    elif value is None or not isclose(value, expected, rel_tol=1e-10, abs_tol=1e-13):
        raise ValueError("F3 summary disagrees with the split-by-seed matrix")


def _panel(entry, *, paired):
    rows = entry["matrix"]
    if len(rows) != 10 or any(len(r) != 10 for r in rows):
        raise ValueError("F3 requires ten splits and ten training seeds")
    valid = [v for r in rows for v in r if v is not None]
    low = -1 if paired else 0
    if (len(valid) != entry["valid_cells"] or any(not isfinite(v) or not low <= v <= 1 for v in valid)
            or (entry["components"] is None) != (len(valid) < 100)):
        raise ValueError("F3 requires valid counts and components only for complete matrices")
    _check(entry["cell_mean"], mean(valid) if valid else None)
    for key, lines in [("by_split", rows), ("by_seed", zip(*rows))]:
        for s, line in zip(entry[key], lines, strict=True):
            values = [v for v in line if v is not None]
            if len(values) != s["count"]:
                raise ValueError("F3 level count disagrees with its matrix")
            _check(s["mean"], mean(values) if values else None)
            _check(s["sample_sd"], stdev(values) if len(values) > 1 else None)
    raw = None
    if entry["components"] is not None:
        # Cross-check the three untruncated estimates before drawing them in squared points.
        a = [s["mean"] for s in entry["by_split"]]
        b = [s["mean"] for s in entry["by_seed"]]
        grand = mean(valid)
        residual = sum((v - a[i] - b[j] + grand)**2 for i, r in enumerate(rows) for j, v in enumerate(r)) / 81
        expected = (stdev(a)**2 - residual/10, stdev(b)**2 - residual/10, residual)
        comps = entry["components"]
        if comps["residual_label"] != RESIDUAL or comps["exploratory"] is not True:
            raise ValueError("F3 residual definition or exploratory flag differs")
        for k, v in zip(PARTS, expected):
            _check(comps["raw"][k], v)
            _check(comps["truncated"][k], max(0, v))
        raw = tuple(10000 * comps["raw"][k] for k in PARTS)

    def points(values):
        return tuple(None if v is None else v*100 for v in values)

    return Panel(tuple(points(row) for row in rows), points(s["mean"] for s in entry["by_split"]),
                 points(s["sample_sd"] for s in entry["by_split"]), len(valid), raw)


def collect(report, dataset, registration):
    if (report["analysis_snapshot"] != registration["snapshot"] or report["manifest_id"] != registration["manifest_id"]
            or (report["experiment"], report["dataset"], report["prediction_seed"]) != ("C", dataset, 3000)
            or report["split_seeds"] != list(SPLITS) or report["training_seeds"] != list(SEEDS)
            or set(report["systems"]) != set(SYSTEMS)):
        raise ValueError(f"Unexpected F3 experiment identity for {dataset}")
    systems = report["systems"]
    result = {name: tuple(_panel(systems[name]["endpoints"][key], paired=False) for key in HEADLINES)
              for name in SYSTEMS}
    for row in report["comparisons"]:
        k = row["contrast"], row["tag"]
        if PAIRS.get(k) != (row["left"], row["right"]) or KEYS[k] in result:
            raise ValueError(f"Duplicate or incompatible F3 contrast for {dataset} {k}")
        result[KEYS[k]] = tuple(_panel(row["endpoints"][key], paired=True) for key in HEADLINES)
        for key in HEADLINES:
            a, b = (systems[arm]["endpoints"][key]["matrix"] for arm in PAIRS[k])
            c = row["endpoints"][key]["matrix"]
            for left, right, diffs in zip(a, b, c):
                for x, y, observed in zip(left, right, diffs):
                    _check(observed, x-y if x is not None and y is not None else None)
    if result.keys() != LABELS.keys():
        raise ValueError(f"Missing F3 contrasts for {dataset}")
    return result


def read_panels(folder, dataset, registration):
    stem = f"{dataset}-c"
    text = (folder / f"{stem}.md").read_text("utf-8")
    links = set(re.findall(r"\]\((" + re.escape(stem) + r"-[0-9a-f]{16}\.json)\)", text))
    if len(links) != 1:
        raise ValueError(f"Missing or ambiguous F3 evidence for {dataset}")
    filename, = links
    raw = (folder / filename).read_bytes()
    if filename != f"{stem}-{sha256(raw).hexdigest()[:16]}.json":
        raise ValueError(f"F3 evidence checksum mismatch for {dataset}")
    return collect(json.loads(raw), dataset, registration)


class _Canvas:
    def __init__(self, width, height, dpi):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        self.figure = Figure(figsize=(width/100, height/100), dpi=dpi, facecolor="white")
        FigureCanvasAgg(self.figure)
        self.ax = self.figure.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
        self.ax.axis("off")

    def label(self, x, y, text, size=10, color=INK, *, bold=False, align="left"):
        self.ax.text(x, y, text, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                     va="center", ha=align)

    def cell(self, x, y, w, h, text, colors, size=9.5):
        from matplotlib.patches import Rectangle
        self.ax.add_patch(Rectangle((x, y), w-1, h-1, facecolor=colors[0], linewidth=0))
        self.label(x + w/2, y + h/2, text, size, colors[1], align="center")

    def save(self):
        output = BytesIO()
        self.figure.savefig(output, format="png")
        return output.getvalue()


def _shade(hue, amount):
    """Blend from near-white, selecting a high-contrast foreground from relative luminance."""
    if not 0 <= amount <= 1:
        raise ValueError("F3 color scale cannot clip values")
    rgb = tuple(((1-amount)*int("f3f6f7"[i:i+2], 16) + amount*int(hue[i+1:i+3], 16))/255 for i in (0, 2, 4))
    light = sum(w*((v+.055)/1.055)**2.4 for w, v in zip((.2126, .7152, .0722), rgb))
    return rgb, ("white" if light < .18 else ("black" if light < .30 else INK))


def _number(value, signed=False):
    """Two decimals, or three for a nonzero value below 0.005. Never scientific notation.

    A magnitude below 0.0005 shows as 0 without a sign, so a bound such as -0.001 keeps its
    sign while floating-point residue does not print as -0.00.
    """
    if value is None:
        return "—"
    if abs(value) < .0005:
        return "0"
    digits = 2 if abs(value) >= .005 else 3
    return format(value, ("+" if signed else "") + f".{digits}f").replace("-", "−")


def _variance(value):
    if value is None:
        return "—"
    if value == 0:
        return "0"
    if abs(value) < .001:
        text = f"{value:.4f}"
        return "0" if float(text) == 0 else text.replace("-", "−")
    digits = 1 if abs(value) >= 100 else 2 if abs(value) >= 1 else 3
    return f"{value:.{digits}f}".replace("-", "−")


def _cell_colors(value, metric, paired, limit):
    if value is None:
        return ABSENT
    hue = (TEAL if (value > 0) == (metric == 0) else RUST) if paired else BLUE
    return _shade(hue, sqrt(abs(value) / limit))


def _limit(peak):
    if peak == 0:
        return 1
    unit = 10 ** (ceil(log10(peak)) - 1)
    return ceil(peak/unit)*unit


def draw_matrix(data, code, *, dpi=175):
    paired = code not in SYSTEMS
    w, gap, top = 1660, 372, 155
    out = _Canvas(w, top + 4*gap + 105, dpi)
    label = out.label
    panels = (30, 850)
    title = f"{code}   /   {LABELS[code]}" if paired else code
    title = {"C1-RF": "Reweighing for random forests   /   RW-RF − B-RF",
             "C2": "Adversarial debiasing   /   ADB − NN"}.get(code, title)
    label(30, 33, f"{title}    ·    Ten splits by ten training seeds", 18, bold=True)
    label(w-30, 33, "F3    /    EXPERIMENT C", 11, MUTED, bold=True, align="right")
    if paired:
        note = "Differences in percentage points. Teal favors the first system and rust favors the second."
    else:
        note = "Values are percentages. Darker blue indicates a larger value."
    label(30, 66, note + "    Each row gives a split mean and the sample SD over available training seeds.", 10.5, MUTED)
    out.ax.hlines(88, 30, w-30, colors=RULE, linewidth=.9)
    limits = []
    for j, (x, heading) in enumerate(zip(panels, HEADLINES.values())):
        peak = max((abs(v) for ds in data.values() for row in ds[code][j].cells for v in row if v is not None), default=0)
        limit = _limit(peak)
        limits.append(limit)
        label(x, 114, heading, 14, bold=True)
        label(x, 137, "higher is better" if j == 0 else "lower is better", 10, MUTED)
        ticks = (-1, -.25, -.05, 0, .05, .25, 1) if paired else (0, .05, .1, .25, .5, .75, 1)
        for i, value in enumerate(ticks):
            v = limit * value
            tick = f"{v:+g}".replace("-", "−") if paired and value else f"{v:g}"
            out.cell(x+333 + i*64, 110, 64, 29, tick, _cell_colors(v, j, paired, limit))
    for i, (ds, title) in enumerate(DATASET_NAMES.items()):
        y = top + gap*i
        out.ax.hlines(y, 30, w-30, colors=RULE, linewidth=.9)
        label(30, y+22, title, 12, bold=True)
        for j, (x, p) in enumerate(zip(panels, data[ds][code])):
            label(x+780, y+22, f"{p.count}/100 cells", 10, MUTED, align="right")
            for m in range(10):
                label(x+71+59*m, y+50, f"m{m}", 10, MUTED, bold=True, align="center")
            label(x+673, y+50, "Mean", 10, bold=True, align="center")
            label(x+746, y+50, "Seed SD", 10, MUTED, bold=True, align="center")
            limit = limits[j]
            for s, row in enumerate(p.cells):
                pos = y + 64 + 26*s
                label(x+5, pos+13, f"s{s}", 10, MUTED, bold=True)
                for m, v in enumerate(row):
                    out.cell(x+41+59*m, pos, 59, 26, _number(v, paired), _cell_colors(v, j, paired, limit), 9)
                label(x+673, pos+13, _number(p.means[s], paired), 9.6, bold=True, align="center")
                label(x+746, pos+13, _number(p.sds[s]), 9.6, MUTED, align="center")
            if p.raw is None:
                label(x+41, y+344, "Incomplete matrix. Variance components unavailable.", 10, MUTED)
            else:
                label(x+41, y+344, "Variance (pp²)", 10, MUTED)
                for dx, part, v in zip((215, 415, 587), ("Split", "Seed", "Residual"), p.raw):
                    label(x+dx, y+344, part, 10, MUTED)
                    label(x+dx+85, y+344, _variance(v), 10, bold=True)
    out.ax.hlines(y+gap, 30, w-30, colors=RULE, linewidth=.9)
    label(30, y+gap+24, "s0–s9 are split seeds 2000–2009. m0–m9 are training seeds 1000–1009. Prediction seed 3000 is fixed. "
          "Square-root color scales are shared across datasets for each outcome.", 10, MUTED)
    label(30, y+gap+51, "Raw variance components in squared percentage points (pp²) are exploratory with ten levels per factor. "
          "Residual denotes interaction plus remaining implementation variation.", 10, MUTED)
    label(30, y+gap+78, "A dash marks an unavailable value. Small estimated components can be negative. "
          "Tables also show components truncated at zero. The 100 cells share splits and seeds.", 10, MUTED)
    return out.save()


def draw_components(data, *, dpi=175):
    """Signed, untruncated variance estimates for all 31 matrices and both outcomes."""
    w, step, cell = 1920, 31, 63
    top = 228
    h = top + len(LABELS)*step + 4*12 + 125
    out = _Canvas(w, h, dpi)
    label = out.label
    label(30, 33, "How much variation is associated with splits and training seeds?", 19, bold=True)
    label(w-30, 33, "F3    /    EXPERIMENT C", 11, MUTED, bold=True, align="right")
    label(30, 69, "Exploratory two-way variance components in squared percentage points (pp²). "
          "Each estimate uses ten splits and ten training seeds at prediction seed 3000.", 11, MUTED)
    out.ax.hlines(93, 30, w-30, colors=RULE, linewidth=.9)
    offsets = (309, 1115)
    stride = cell*3 + 6
    peak = max((abs(v) for ds in data.values() for panels in ds.values() for p in panels if p.raw for v in p.raw),
               default=0)
    limit = _limit(peak)

    def colors(v):
        if v is None:
            return ABSENT
        return _shade(BLUE if v >= 0 else RUST, (abs(v)/limit)**.25)

    for j, (x, title) in enumerate(zip(offsets, HEADLINES.values())):
        label(x, 124, title, 14, bold=True)
        for i, ds in enumerate(DATASET_NAMES.values()):
            dx = x + i*stride
            label(dx+1.5*cell, 166, ds, 10.5, bold=True, align="center")
            for k, word in enumerate(("Split", "Seed", "Resid.")):
                label(dx+(k+.5)*cell, 198, word, 9.5, MUTED, bold=True, align="center")
    for j, value in enumerate((-limit, -.01*limit, 0, .01*limit, limit, None)):
        out.cell(1467 + j*70, 109, 70, 29, _variance(value), colors(value))
    label(30, 198, "System or paired difference", 10.5, MUTED, bold=True)
    previous = None
    y = top - 12
    for name, caption in LABELS.items():
        group = "System" if name in SYSTEMS else name.split("-")[0]
        if previous != group:
            out.ax.hlines(y+6, 30, w-30, colors=RULE, linewidth=.85)
            y += 12
            if group != "System":
                label(30, y+step/2, group, 10, MUTED, bold=True)
            previous = group
        label(78 if name not in SYSTEMS else 30, y+step/2, caption, 10)
        for i, ds in enumerate(DATASET_NAMES):
            for x, p in zip(offsets, data[ds][name]):
                dx = x + i*stride
                for k, v in enumerate(p.raw or (None,)*3):
                    out.cell(dx+k*cell, y, cell, step, _variance(v), colors(v))
        y += step
    out.ax.hlines(y+6, 30, w-30, colors=RULE, linewidth=.9)
    label(30, y+32, "Blue indicates positive estimates and rust indicates negative estimates. "
          "A common fourth-root color scale preserves detail across magnitudes. Dashes mark incomplete matrices.", 10.5, MUTED)
    label(30, y+61, "Resid. denotes interaction plus remaining implementation variation. One observation per cell "
          "prevents separate estimation of those terms. Only ten levels of each factor are observed.", 10.5, MUTED)
    label(30, y+90, "Negative method-of-moments estimates are retained. The tables also show values truncated at zero. "
          "Guard thresholds share the same two sources within each cell.", 10.5, MUTED)
    return out.save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/figures")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--matrix", action="append", choices=list(LABELS),
                       help="Choose one system or paired contrast per option. Defaults to C1-RF and C2.")
    which.add_argument("--all-matrices", action="store_true", help="Also draw all other systems and comparisons.")
    args = parser.parse_args(argv)
    _, registration = verified_ledger(FROZEN, require_frozen=True)
    data = {ds: read_panels(args.tables, ds, registration) for ds in DATASET_NAMES}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panels = LABELS if args.all_matrices else args.matrix or DEFAULT
    for key in ("components", *panels):
        slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")
        path = args.output_dir / f"experiment-c-{slug}.png"
        content = draw_components(data) if key == "components" else draw_matrix(data, key)
        atomic_write(path, content)
        print(path, flush=True)


if __name__ == "__main__":
    main()
