"""Publication tables for the crossed split and training-seed analysis."""
import csv
from hashlib import sha256
from io import StringIO
import json

from scripts.c_statistics import SPLITS, SEEDS
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write


BA, GAP = HEADLINES
PARTS = ("split", "seed", "residual")
DESIGN = (
    "Each dataset uses ten partitions (s0–s9, split seeds 2000–2009) crossed with the same ten training "
    "seeds (m0–m9, seeds 1000–1009). Prediction seed 3000, one-hot encoding and access to the protected "
    "attribute are fixed. Each contrast subtracts the second system from the first in the same cell. "
    "Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system."
)
LIMITS = (
    "These estimates are exploratory. Each factor has only ten levels, the test sets overlap and each "
    "cell has one realization. The residual combines **interaction plus remaining implementation variation**. "
    "Their separate contributions cannot be identified. The cells share splits and seeds, so there is no "
    "independent-trials interval for the grid. Experiments A and B supply overlap checks only."
)
UNITS = (
    "Individual results are percentages and paired differences are percentage points. SD is the sample "
    "standard deviation. A dash marks an unavailable value. A dagger (†) marks a summary restricted to "
    "the available cells. Cells carry equal weight in the overall mean. A level with no observations has "
    "no mean and a level with fewer than two observations has no SD."
)
TERMS = (
    "B-RF and RW-RF are the baseline and reweighted random forests. ADB is adversarial debiasing, NN its "
    "neural-network control and EG-LR the Exponentiated Gradient reduction with a logistic oracle. "
    "CEO and TO denote calibrated equalized odds and threshold optimization on the indicated parent. "
    "Guard[t] chooses CEO(ADB) or RW-RF using validation data and a group support threshold of t."
)


def _row(cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def _value(x, signed=False, *, variance=False):
    if x is None:
        return "—"
    if x == 0:
        return "0"
    v = x * (10000 if variance else 100)
    spec = ".3g" if abs(v) < .005 else (".3f" if variance else ".2f")
    return format(v, ("+" if signed else "") + spec).replace("-", "−")


def _range(desc, signed=False):
    if not desc["count"]:
        return "—"
    return f"{_value(desc['min'], signed)} to {_value(desc['max'], signed)}"


def _component(e, key):
    c = e["components"]
    if c is None:
        return "—"
    raw, nonnegative = c["raw"][key], c["truncated"][key]
    label = _value(raw, variance=True)
    if raw != nonnegative:
        label += " → " + _value(nonnegative, variance=True)
    return label


def _frequency(event):
    if not event["evaluable"]:
        return "—"
    return f"{event['numerator']}/{event['evaluable']}" + (" †" if event["valid_only"] else "")


def _entries(report):
    for r in report["comparisons"]:
        yield f"{r['contrast']} · {r['left']} − {r['right']}", r
    yield from report["systems"].items()


def _identifiers(report, name, r, key):
    return [report["dataset"], r.get("contrast", "system"), r.get("tag"), r.get("left", name), r.get("right"), key]


def exports(reports):
    """Keep original-scale data and full precision in both tab-separated files."""
    one, two = StringIO(), StringIO()
    grid, estimates = [csv.writer(dst, delimiter="\t", lineterminator="\n") for dst in (one, two)]
    identity = ["dataset", "contrast", "tag", "left", "right", "endpoint"]
    grid.writerow([*identity, "split_seed", *[str(s) for s in SEEDS], "valid_seeds", "mean", "seed_sd",
                   "median", "min", "max", "exclusions"])
    summaries = ("split_mean_spread", "seed_mean_spread", "within_split_sd_spread")
    fields = ("count", "mean", "sample_sd", "median", "min", "max")
    estimates.writerow([*identity, "valid_cells", "cell_mean", *[f"{s}_{k}" for s in summaries for k in fields],
                        *[f"{kind}_{k}" for kind in ("raw", "truncated") for k in PARTS], "no_components_reason"])
    for report, _ in reports.values():
        for name, r in _entries(report):
            for key in HEADLINES:
                e = r["endpoints"][key]
                ids = _identifiers(report, name, r, key)
                for s, values, by in zip(SPLITS, e["matrix"], e["by_split"], strict=True):
                    if len(values) != 10 or by["count"] != sum(v is not None for v in values):
                        raise ValueError(f"Inconsistent split summary for {name} {s}")
                    grid.writerow([*ids, s, *values, by["count"], by["mean"], by["sample_sd"], by["median"],
                                   by["min"], by["max"], json.dumps(e["excluded"].get(str(s), {}), sort_keys=True)])
                c = e["components"]
                if (c is None) != (e["valid_cells"] != 100):
                    raise ValueError(f"Components require exactly 100 valid cells for {name}")
                estimates.writerow([*ids, e["valid_cells"], e["cell_mean"], *[e[s][k] for s in summaries for k in fields],
                                    *[c[kind][k] if c else None for kind in ("raw", "truncated") for k in PARTS],
                                    e["no_components_reason"]])
    return one.getvalue(), two.getvalue()


def _summary(report, key):
    yield f"## {HEADLINES[key]}"
    yield ""
    yield "| System or difference | Cells | Mean | Split means | Seed means | Median seed SD within split | Split variance | Seed variance | Residual |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for name, row in _entries(report):
        e = row["endpoints"][key]
        paired = "left" in row
        yield _row([name, f"{e['valid_cells']}/100" + (" †" if e["valid_only"] else ""),
                    _value(e["cell_mean"], paired), _range(e["split_mean_spread"], paired),
                    _range(e["seed_mean_spread"], paired), _value(e["within_split_sd_spread"]["median"]),
                    *[_component(e, k) for k in PARTS]])
    yield ""


def _matrices(report):
    yield "## Split-by-seed matrices"
    yield ""
    yield ("Each panel gives both endpoints. The last two rows summarize each training seed across available "
           "splits. SD at the right of each split row measures variation across training seeds.")
    yield ""
    for name, row in _entries(report):
        yield f"<details><summary>{name}</summary>"
        yield ""
        paired = "left" in row
        for key, title in HEADLINES.items():
            e = row["endpoints"][key]
            yield f"**{title}** · {e['valid_cells']}/100 cells"
            yield ""
            yield _row(["Split", *[f"m{j}" for j in range(10)], "n", "Mean", "SD"])
            yield _row(["---"] + ["---:"] * 13)
            for i, (values, level) in enumerate(zip(e["matrix"], e["by_split"], strict=True)):
                yield _row([f"s{i}", *[_value(v, paired) for v in values], level["count"],
                            _value(level["mean"], paired), _value(level["sample_sd"])])
            for label, field in (("Mean", "mean"), ("SD", "sample_sd")):
                yield _row([label, *[_value(v[field], paired and field == "mean") for v in e["by_seed"]], "", "", ""])
            yield ""
        yield "</details>"
        yield ""


def _coverage(report):
    yield "## Coverage and prediction stability"
    yield ""
    yield ("Each system has 100 planned outputs. Failed fits and the requests they blocked are counted "
           "separately. Each split column gives distinct test score vectors / distinct test decision vectors "
           "among completed training runs. Equal outputs alone do not establish invariance to the training seed.")
    yield ""
    yield _row(["System", "Outputs", "Failed fits", "Blocked", "Constant", "Near constant", *[f"s{i}" for i in range(10)]])
    yield _row(["---"] + ["---:"] * 15)
    for name, system in report["systems"].items():
        a = system["accounting"]
        fit = "—" if name in report["policies"] else a["failed_fits"]
        yield _row([name, a["completed"], fit, a["blocked"], _frequency(system["events"]["constant_predictions"]),
                    _frequency(system["events"]["near_constant_predictions"]),
                    *[f"{r['distinct_score_vectors']}/{r['distinct_decision_vectors']}" for r in system["stability"]]])
    yield ""
    if report["systems"]["EG-LR"]["invariance"]["verified"]:
        yield ("For EG-LR the ten outputs agreed within each split. The pinned logistic solver and "
               "reduction path use no training-seed draw. Randomized decisions use the fixed prediction "
               "seed. Implementation evidence is in the linked JSON.")
        yield ""
    yield "## Descriptive frequencies"
    yield ""
    yield ("Joint improvement requires a narrower EO gap and no more than a two-point BA loss. Recall loss "
           "means either group's favorable-class recall fell by more than two points. Both events can occur "
           "in the same cell. Each entry shows the count over evaluable cells. Split-specific denominators, "
           "exclusions and training seeds are in the evidence.")
    yield ""
    yield "| Comparison | Joint improvement | Recall loss |"
    yield "| --- | ---: | ---: |"
    for name, row in _entries(report):
        if "left" in row:
            yield _row([name, *[_frequency(row["events"][k]) for k in ("joint_improvement", "recall_deterioration")]])
    yield ""
    yield ("Deterioration after acceptance means the candidate had lower test BA or a wider EO gap than "
           "its forest fallback. Fallback failures use selected fallbacks as the denominator. Thresholds "
           "reuse the same cells. Turning the guard off returns the raw candidate's outcome.")
    yield ""
    yield "| Guard | Accepted | Fallback | Deterioration after acceptance | Failed fallback |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for t in (0, 25, 50, 100):
        name = f"Guard[{t}]"
        p = report["policies"][name]
        yield _row([name, *[_frequency(p[k]) for k in ("acceptance", "fallback", "deterioration", "selected_fallback_failure")]])
    yield ""
    if report["dataset"] == "german":
        yield ("The smaller validation group has 38 observations on every split. Thresholds 50 and 100 "
               "therefore always select the forest. The raw candidate can still have a failed fit.")
        yield ""


def dataset_table(report, evidence):
    title = DATASET_NAMES[report["dataset"]]
    lines = [
        f"# {title} · Experiment C", "",
        f"[Cross-dataset results](experiment-c.md) · [All matrices](#split-by-seed-matrices) · "
        f"[Prediction stability](#coverage-and-prediction-stability) · [Descriptive frequencies](#descriptive-frequencies) · "
        f"[Full-precision evidence and receipts]({evidence})", "",
        DESIGN, "", TERMS, "", UNITS, "",
        "Split means and seed means show the minimum and maximum across observed levels. "
        "The last three columns give exploratory variance components in squared percentage points. "
        "An arrow shows a negative raw estimate followed by its zero-truncated value. Other estimates "
        "are unchanged by truncation. Incomplete matrices receive descriptive summaries only.", "",
        LIMITS, "", *_summary(report, BA), *_summary(report, GAP), *_coverage(report), *_matrices(report)]
    return "\n".join(lines)


def _key_results(reports):
    rows = {(ds, r["contrast"]): r for ds, (report, _) in reports.items()
            for r in report["comparisons"] if r["contrast"] in ("C1", "C2")}
    rf = rows["compas", "C1"]
    neural = rows["compas", "C2"]["endpoints"]
    g, b = neural[GAP], neural[BA]
    yield "## What changed across training seeds?"
    yield ""
    yield ("**COMPAS.** For adversarial debiasing versus the neural control, the mean BA difference "
           f"across splits was {_value(b['by_seed'][0]['mean'], True)} points at m0, the training seed "
           f"used in Experiment B. Across all ten training seeds the mean was **{_value(b['cell_mean'], True)} "
           f"points**. Seed-specific means ranged from {_range(b['seed_mean_spread'], True)} points for BA "
           f"and {_range(g['seed_mean_spread'], True)} points for the EO gap. The seed component was "
           "the largest of the three estimated variance components for both differences.")
    yield ""
    yield ("On the same dataset the reweighted forest narrowed the EO gap on average in all ten splits. "
           f"It met the joint-improvement criterion in {_frequency(rf['events']['joint_improvement'])} cells. "
           f"At least one group's recall still fell by more than two points in {_frequency(rf['events']['recall_deterioration'])} "
           "cells. The criterion limits BA loss to two points and requires a narrower gap.")
    yield ""
    yield ("**German Credit.** Reweighing changed the forest's mean BA by "
           f"{_value(rows['german', 'C1']['endpoints'][BA]['by_seed'][0]['mean'], True)} points at m0 "
           f"and {_value(rows['german', 'C1']['endpoints'][BA]['cell_mean'], True)} points across the grid. "
           "The residual was the largest component of both forest differences on all four datasets. "
           "The change associated with a training seed can therefore depend on the split. The residual "
           "also includes any remaining implementation variation.")
    yield ""
    yield ("For each comparison below, the split range spans the ten means over seeds. The seed range "
           "spans the ten means over splits. All changes are in percentage points. The final three columns "
           "show variance components in squared percentage points (pp²). Negative estimates are followed "
           "by their zero-truncated values.")
    yield ""
    for c, title in (("C1", "Reweighted forest − baseline forest"), ("C2", "Adversarial debiasing − neural control")):
        yield f"### {c} · {title}"
        yield ""
        yield "| Dataset | Endpoint | Grid mean | Split range | Seed range | Median SD within split | Split pp² | Seed pp² | Residual pp² |"
        yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        for ds, label in DATASET_NAMES.items():
            for k, endpoint in ((BA, "BA"), (GAP, "EO gap")):
                e = rows[ds, c]["endpoints"][k]
                yield _row([label, endpoint, _value(e["cell_mean"], True), _range(e["split_mean_spread"], True),
                            _range(e["seed_mean_spread"], True), _value(e["within_split_sd_spread"]["median"]),
                            *[_component(e, p) for p in PARTS]])
        yield ""


def overview(reports):
    lines = [
        "# Experiment C · data splits and training seeds", "",
        "[Registered design](../../research/analysis_plan.md#6-procedures-by-experiment) · "
        "[Full matrices](experiment-c-matrices.tsv) · [Variance components and spreads](experiment-c-components.tsv)", "",
        DESIGN, "", LIMITS, "",
        "**Figure 3** · [Reweighing in random forests](../figures/experiment-c-c1-rf.png) · "
        "[Adversarial debiasing](../figures/experiment-c-c2.png) · "
        "[Variance components for all systems and differences](../figures/experiment-c-components.png)", "",
        "| Dataset | System outputs | Paired differences | Complete endpoint matrices | Failed fits | Blocked predictions |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    matrices = []
    for ds, (report, _) in reports.items():
        counts = [row["accounting"] for row in report["systems"].values()]
        paired = sum(r["paired_cells"] for r in report["comparisons"])
        grid = [e for _, r in _entries(report) for e in r["endpoints"].values()]
        matrices.extend(grid)
        lines.append(_row([f"[{DATASET_NAMES[ds]}]({ds}-c.md)", f"{sum(c['completed'] for c in counts):,}/1,700",
                           f"{paired:,}/1,400", f"{sum(e['components'] is not None for e in grid)}/62",
                           sum(c["failed_fits"] for c in counts), sum(c["blocked"] for c in counts)]))
    incomplete = sum(e["components"] is None for e in matrices)
    neg = sum(x < 0 for e in matrices if e["components"] for x in e["components"]["raw"].values())
    raw = reports["german"][0]["systems"]
    lines += [
        "", f"Each dataset page includes all 17 systems and 14 paired comparisons. Of {len(matrices)} endpoint matrices, "
        f"{incomplete} had missing cells and receive descriptive summaries only. All affected matrices involved "
        "strict calibrated equalized odds on German Credit. Failed fits by parent were "
        + ", ".join(f"{n} ({raw[f'CEO({n})']['accounting']['failed_fits']})" for n in ("B-RF", "RW-RF", "NN", "ADB"))
        + ". A failed fit can affect more than one paired comparison.", "",
        *_key_results(reports),
        "## Calculation and interpretation", "", TERMS, "",
        "For a complete grid the balanced two-way method of moments estimates a random intercept for each "
        "factor. Subtract the residual mean square from the corresponding factor mean square, then divide by "
        "the ten levels of the other factor. The residual component is the residual mean square. The degrees of "
        "freedom are 9 for splits, 9 for seeds and 81 for the residual. The inputs use exact fractions from the "
        "registered evaluator's confusion counts.", "",
        f"The raw calculation yielded {neg} negative component estimates. Sampling variation can produce negative "
        "estimates with only ten observed levels. Both the raw estimates and a separate version truncated at "
        "zero are provided. No cells were filled in. Quantities based on available observations in an incomplete "
        "grid can reflect which runs completed.", "",
        "The matrix file contains ten rows per endpoint matrix. The component file includes the observed spread "
        "of split means, seed means and within-split SDs. Both files use proportions and their differences on "
        "the original scale. Multiply by 100 for percentage points and by 10,000 for variance in pp². An empty "
        "numeric field marks an unavailable value. The per-dataset JSON records the source checksums, reasons, "
        "split summaries and event denominators.", "",
        "## Reproduction", "",
        "Run from the project root on laptop A with the campaign outputs and the linked A and B reports present. "
        "The first command verifies the saved attempts and shared cells. The second reads the linked C evidence "
        "and produces the three figures. Add `--all-matrices` to the second command to draw each system and comparison.", "",
        "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_c",
        r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_c", "```", "",
    ]
    return "\n".join(lines)


def publish(reports, output_dir):
    if reports.keys() != DATASET_NAMES.keys():
        raise ValueError("Expected all four Experiment C datasets")
    ordered = {ds: reports[ds] for ds in DATASET_NAMES}
    for ds, (r, filename) in ordered.items():
        content = (output_dir / filename).read_bytes()
        if (filename != f"{ds}-c-{sha256(content).hexdigest()[:16]}.json" or r != json.loads(content)
                or r["experiment"] != "C" or r["dataset"] != ds or r["split_seeds"] != list(SPLITS)
                or r["training_seeds"] != list(SEEDS) or len(r["systems"]) != 17 or len(r["comparisons"]) != 14):
            raise ValueError(f"Inconsistent Experiment C evidence for {ds}")
    grids, summaries = exports(ordered)
    atomic_write(output_dir / "experiment-c-matrices.tsv", grids.encode())
    atomic_write(output_dir / "experiment-c-components.tsv", summaries.encode())
    for ds, (r, filename) in ordered.items():
        atomic_write(output_dir / f"{ds}-c.md", dataset_table(r, filename).encode())
    index = output_dir / "experiment-c.md"
    atomic_write(index, overview(ordered).encode())
    return index
