"""Render Experiment B summaries and all per-split endpoint values from versioned evidence."""
import csv
from hashlib import sha256
from io import StringIO
import json

from scripts.reproduce import DATASET_NAMES, FAMILY_NAMES, HEADLINES, atomic_write
from scripts.bootstrap_metrics import ALL_ENDPOINTS


BA, GAP = HEADLINES
BLOCKS = [str(2000 + n) for n in range(10)]
LABELS = [f"s{n}" for n in range(10)]
INTRO = (
    "The same training seed (1000) and prediction seed (3000) apply to ten partitions of each dataset. "
    "Each difference compares systems on the same split. Means give each available pair equal weight. "
    "Brackets give pointwise 95% percentile intervals from 10,000 paired split draws (PCG64, seed 4000). "
    "They describe variation under this partition procedure on the available dataset. Test sets overlap. "
    "The shared s0/m0 run also appears in Experiment A."
)
DIRECTION = (
    "Estimates are percentage points, left minus right. Higher balanced accuracy (BA) and a smaller "
    "equalized-odds gap (EO gap) favor the left system. **Joint** counts splits on which the gap narrowed "
    "and BA fell by at most 2 points or rose. **Recall loss** counts splits on which either group's recall "
    "fell by more than 2 points. The events can overlap. Frequencies are descriptive."
)
MISSING = (
    "A dagger (†) marks an estimate conditional on the available pairs or completed runs. "
    "A dash denotes an unavailable value. Failure of a raw model remains visible even when a policy uses its fallback."
)
METHODS = (
    "B and RW denote baseline and reweighted training. LR is logistic regression and RF is random forest. "
    "ADB is adversarial debiasing and NN its neural-network control. RRS and URS use reweighted and uniform "
    "training draws at sampler seed 5000. EG is the Exponentiated Gradient reduction. CEO is calibrated "
    "equalized odds and TO is threshold optimization. Parentheses identify the fitted parent."
)
COMMAND = [
    "## Reproduction", "",
    "Run from the project root in the reference environment on laptop A. The first command rechecks "
    "the campaign attempts before reusing a matching estimate. Add `--recompute` for fresh split draws. "
    "The second command rebuilds the split figures.", "",
    "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_b",
    r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_b", "```", "",
]


def _row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _number(value, signed=True):
    if value is None:
        return "—"
    if value == 0:
        return "0.00"
    pp = 100 * value
    spec = ".2f" if abs(pp) >= .005 else ".3g"
    return format(pp, ("+" if signed else "") + spec).replace("-", "−")


def _summary(item, key, *, signed=True):
    entry = item["endpoints"][key]
    result = _number(entry["estimate"], signed)
    if entry["interval"] is not None:
        a, b = entry["interval"]
        result += f" [{_number(a, signed)}, {_number(b, signed)}]"
    return result + (" †" if entry["valid_only"] and entry["estimate"] is not None else "")


def _frequency(item):
    if not item["evaluable"]:
        return "—"
    return f"{item['numerator']}/{item['evaluable']}" + (" †" if item["valid_only"] else "")


def _comparison(row):
    return f"{row['contrast']} · {row['left']} − {row['right']}"


def _common(row):
    return [f"{len(row['paired_splits'])}/10", _summary(row, BA), _summary(row, GAP)]


def _events(row):
    return [_frequency(row["events"][k]) for k in ("joint_improvement", "recall_deterioration")]


def _tsv(data):
    """One record per endpoint. Preserve full precision, exclusions, and all ten split positions."""
    text = StringIO()
    writer = csv.writer(text, delimiter="\t", lineterminator="\n")
    columns = ["dataset", "contrast", "tag", "left", "right", "endpoint", "planned", "completed",
               "metric_valid", "completed_metric_undefined", "valid_only", "estimate", "lower_95", "upper_95",
               "valid_only_lower_95", "valid_only_upper_95", "valid_replicates", "undefined_replicates",
               "mean_on_valid", "sample_sd", "median", "quantile_0.025", "quantile_0.975", "min", "max",
               *LABELS, "unavailable_splits", "undefined_reasons", "no_interval_reason"]
    writer.writerow(columns)
    for name, row in [*data["systems"].items(), *((None, row) for row in data["comparisons"])]:
        for k in ALL_ENDPOINTS:
            e = row["endpoints"][k]
            d = e["descriptives"]
            valid_bounds = e["valid_only_interval"] if e["interval"] is None else None
            writer.writerow([
                data["dataset"], row.get("contrast", "system"), row.get("tag"), row.get("left", name),
                row.get("right"), k, 10, d["completed"], d["metric_valid"], d["completed_metric_undefined"],
                e["valid_only"], e["estimate"], *(e["interval"] or [None, None]), *(valid_bounds or [None, None]),
                e["valid_replicates"], e["undefined_replicates"], d["mean"], d["sample_sd"], d["median"],
                d["quantile_0.025"], d["quantile_0.975"], *(d["range"] or [None, None]),
                *(e["block_values"][s] for s in BLOCKS),
                ",".join(sorted(row["excluded"])), json.dumps(e["undefined_reasons"], sort_keys=True),
                e.get("no_interval_reason")])
    return text.getvalue()


def _policies(data):
    yield "## Validation decisions"
    yield ""
    yield ("Guard[t] uses CEO(ADB) with the RW-RF fallback. Guard-LR[t] changes only the fallback to RW-LR. "
           "The threshold t specifies minimum validation rows per group. Zero disables that support test. "
           "The legacy adaptive policy clips scores, evaluates three CEO costs and can fall back to RW-RF. "
           "A deterioration means lower test BA or a wider test EO gap than the fallback on an accepted split. "
           "Fallback failures use selected fallbacks as their denominator. Thresholds reuse splits.")
    yield ""
    yield "| Policy | Accepted | Fallback | Worse on acceptance | Failed fallback | Support ruled out acceptance |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: |"
    for name in [f"{base}[{t}]" for base in ("Guard", "Guard-LR") for t in (0, 25, 50, 100)] + ["Legacy adaptive CEO"]:
        p = data["policies"][name]
        yield _row([name, *[_frequency(p[k]) for k in ("acceptance", "fallback", "deterioration", "selected_fallback_failure")],
                    f"{len(p['support_rejection_splits'])}/10"])
    yield ""
    if data["dataset"] == "german":
        yield ("The smaller validation group always has 38 rows. Both guard variants at 50 and 100 and "
               "the adaptive policy therefore always use their fallbacks. These comparisons measure fallback behavior.")
        yield ""
    yield ("Legacy candidate fits can return invalid mixing rates under the historical comparison rule. "
           "The three rows count candidates separately. The S2 contrast measures the entire adaptive policy.")
    yield ""
    yield "| Cost | Completed | Invalid rates | Selected | Selected with invalid rates |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for name, r in data["policies"]["Legacy adaptive CEO"]["adaptive_costs"].items():
        yield _row([name.upper() if name != "weighted" else "Weighted", r["completed"], len(r["invalid_rates"]),
                    len(r["selected"]), len(r["selected_with_invalid_rates"])])
    yield ""


def _systems(data):
    yield "## Individual systems and failed attempts"
    yield ""
    yield ("Means and intervals here are percentages over each system's own completed splits. They use a "
           "single-system bootstrap. The paired comparison above can have fewer splits. Blocked predictions "
           "are separate from the failed fits that caused them. Each fitted system has ten planned fits. "
           "Policies copy a selected output. Constant and near-constant counts use completed outputs.")
    yield ""
    yield "| System | Runs | Failed fits | Blocked predictions | BA | EO gap | Constant | Near constant |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for name, row in data["systems"].items():
        a = row["accounting"]
        fit = _frequency(row["events"]["fit_failure"]) if "fit_failure" in row["events"] else "—"
        yield _row([name, f"{a['completed']}/10", fit, a["blocked"], _summary(row, BA, signed=False),
                    _summary(row, GAP, signed=False), _frequency(row["events"]["constant_predictions"]),
                    _frequency(row["events"]["near_constant_predictions"])])
    yield ""
    failed = [(n, sorted(row["excluded"])) for n, row in data["systems"].items() if row["excluded"]]
    if failed:
        yield "**Splits without a prediction**"
        yield ""
        for name, seeds in failed:
            yield f"- {name} on " + ", ".join(f"s{int(s)-2000}" for s in seeds)
        yield ""


def _dataset(data, filename):
    ds = data["dataset"]
    rows = data["comparisons"]
    lines = [
        f"# {DATASET_NAMES[ds]} · Experiment B", "",
        f"[Four-dataset overview](experiment-b.md) · [Split figure](../figures/{ds}-b-splits.png) · "
        f"[All 80 endpoints by split]({ds}-b-endpoints.tsv) · [Estimates and campaign receipts]({filename})", "",
        INTRO, "", DIRECTION, "", METHODS, "", MISSING, "",
        "## Main comparisons", "",
        "| Comparison | Pairs | BA | EO gap | Joint | Recall loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines += [_row([_comparison(r), *_common(r), *_events(r)]) for r in rows if r["contrast"].startswith("C")]
    lines += ["", "## Sensitivity comparisons", "",
              "| Comparison | Pairs | BA | EO gap |", "| --- | ---: | ---: | ---: |"]
    lines += [_row([_comparison(r), *_common(r)]) for r in rows if r["contrast"].startswith("S")]
    lines += ["", *_policies(data), *_systems(data), "## All split differences", "",
              "Columns s0–s9 correspond to split seeds 2000–2009. Values are percentage points.", ""]
    for key, title in HEADLINES.items():
        lines += [f"<details><summary>{title} · 44 comparisons</summary>", "",
                  _row(["Comparison", *LABELS]), _row(["---"] + ["---:"] * 10)]
        for r in rows:
            values = r["endpoints"][key]["block_values"]
            lines.append(_row([_comparison(r)] + [_number(values[s]) for s in BLOCKS]))
        lines += ["", "</details>", ""]
    lines += [
        "## Reading the endpoint file", "",
        f"The [tab-separated file]({ds}-b-endpoints.tsv) contains one row per system or comparison and endpoint. "
        "Rates and differences use the original scale. Counts stay in observations. The estimate uses all completed "
        "splits for that system or pair. Descriptives use metric-valid values. Empty cells denote missing values. "
        "Unavailable splits identify failed or blocked runs. Undefined reasons follow the left and right arm order.", "",
        "A draw containing an undefined metric is invalid. Only valid-only bounds can be shown when some draws are "
        "invalid. Log-DI requires positive selection rates in every completed block. The evidence lists zero-rate "
        "cases, source attempts and the score semantics for each split. EG scores are probabilities of decisions, "
        "so outcome Brier scores are undefined.", "", *COMMAND,
    ]
    return "\n".join(lines)


def _c1_findings(reports):
    rows = [(ds, row) for ds, (r, _) in reports.items() for row in r["comparisons"] if row["contrast"] == "C1"]
    if len(rows) != 20 or any(len(row["paired_splits"]) != 10 for _, row in rows):
        raise ValueError("Expected 20 complete reweighing comparisons")
    gaps = [r["endpoints"][GAP] for _, r in rows]
    lower = sum(g["estimate"] < 0 for g in gaps)
    below = sum(g["interval"][1] < 0 for g in gaps)
    losses = sum(r["endpoints"][BA]["estimate"] < 0 for _, r in rows)
    yield (f"Reweighing narrowed the mean EO gap in **{lower} of 20 comparisons**. In {below} of 20, the "
           f"pointwise gap interval was entirely below zero. Mean BA fell in {losses} of 20 comparisons. "
           "Each comparison used all ten splits. These counts summarize related comparisons across five "
           "model families and four datasets.")
    yield ""
    for ds, r in rows:
        if r["endpoints"][BA]["interval"][0] > 0 and r["endpoints"][GAP]["interval"][1] < 0:
            yield (f"Both intervals favored reweighing for {FAMILY_NAMES[r['tag']]} on {DATASET_NAMES[ds]}. "
                   f"BA changed by {_summary(r, BA)} points and the EO gap by {_summary(r, GAP)} points.")
            yield ""
    overlap = []
    for ds, r in rows:
        if ds != "compas" or r["events"]["joint_improvement"]["numerator"] != 10:
            continue
        recall = r["endpoints"]["group_1.recall"]
        if all(d is not None and d < -.02 for d in recall["block_values"].values()):
            overlap.append(f"{FAMILY_NAMES[r['tag']]} ({_number(recall['estimate'])} points on average)")
    if overlap:
        yield ("On COMPAS, the joint criterion was met on every split while reference-group recall "
               "also fell by more than 2 points on every split for " + " and ".join(overlap) + ". "
               "The joint criterion limits overall BA loss. It sets no floor for either group's recall.")
        yield ""


def _overview(reports):
    lines = [
        "# Experiment B · sensitivity to data splits", "",
        "[Registered procedure](../../research/analysis_plan.md#6-procedures-by-experiment) · "
        "[COMPAS screening-date sensitivity](compas-d21.md)", "", INTRO, "", DIRECTION, "",
        "| Dataset | All 44 comparisons | Main split figure | All 80 endpoints | Raw fit failures | Blocked predictions |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for ds, (report, _) in reports.items():
        counts = [row["accounting"] for row in report["systems"].values()]
        lines.append(_row([DATASET_NAMES[ds], f"[Results and policies]({ds}-b.md)",
                           f"[View figure](../figures/{ds}-b-splits.png)", f"[TSV]({ds}-b-endpoints.tsv)",
                           sum(c["failed_fits"] for c in counts), sum(c["blocked"] for c in counts)]))
    lines += ["", "## C1 · Reweighing versus baseline", "", *_c1_findings(reports),
              "| Dataset | Model family | BA | EO gap | Joint | Recall loss |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for ds, (report, _) in reports.items():
        for row in report["comparisons"]:
            if row["contrast"] == "C1":
                lines.append(_row([DATASET_NAMES[ds], FAMILY_NAMES[row["tag"]], *_common(row)[1:], *_events(row)]))
    lines += ["", "## Other comparisons", "", METHODS, "", MISSING, "",
              "The raw CEO fits that fail on German Credit leave fewer pairs in some contrasts. OFF returns "
              "the candidate's raw status. Active policies can instead choose their fallback. On German Credit "
              "the smaller validation group has 38 rows. At thresholds 50 and 100 the guards always fall back, "
              "as does the legacy adaptive selector.", ""]
    for contrast, label in [("C2", "Adversarial debiasing"), ("C3", "Training-row resampling"),
                            ("C4", "Equalized-odds reductions"), ("C5", "Postprocessors against their parent"),
                            ("C6", "Postprocessors on a shared parent"), ("C7", "Guard thresholds"),
                            ("S1", "Logistic versus forest fallback"), ("S2", "Legacy adaptive versus raw CEO")]:
        lines += [f"<details><summary>{contrast} · {label}</summary>", "",
                  "| Dataset | Comparison | Pairs | BA | EO gap |", "| --- | --- | ---: | ---: | ---: |"]
        for ds, (report, _) in reports.items():
            for row in report["comparisons"]:
                if row["contrast"] == contrast:
                    lines.append(_row([DATASET_NAMES[ds], _comparison(row), *_common(row)]))
        lines += ["", "</details>", ""]
    return "\n".join([*lines, *COMMAND])


def publish(reports, output_dir):
    if reports.keys() != DATASET_NAMES.keys():
        raise ValueError("Expected all four Experiment B datasets")
    ordered = {ds: reports[ds] for ds in DATASET_NAMES}
    for ds, (report, filename) in ordered.items():
        content = (output_dir / filename).read_bytes()
        if (filename != f"{ds}-b-{sha256(content).hexdigest()[:16]}.json" or report != json.loads(content)
                or report["dataset"] != ds or report["experiment"] != "B" or len(report["comparisons"]) != 44
                or len(report["systems"]) != 37 or len(report["policies"]) != 9):
            raise ValueError(f"Inconsistent Experiment B evidence for {ds}")
        for row in report["comparisons"]:
            if row["contrast"] == "C1" and len(row["paired_splits"]) != 10:
                raise ValueError(f"Incomplete frozen C1 comparison for {ds}")
        atomic_write(output_dir / f"{ds}-b-endpoints.tsv", _tsv(report).encode())
        atomic_write(output_dir / f"{ds}-b.md", _dataset(report, filename).encode())
    index = output_dir / "experiment-b.md"
    atomic_write(index, _overview(ordered).encode())
    return index
