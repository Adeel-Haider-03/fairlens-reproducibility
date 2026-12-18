"""Publish T6 and the split-level Experiment D supplement from hashed campaign evidence."""
import csv
from hashlib import sha256
from io import StringIO
import json
import re

from scripts.b_tables import BLOCKS, LABELS, METHODS, _comparison, _frequency, _number, _row, _summary
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from scripts.experiment_d import ALTERNATIVES, CONDITIONS, DATASETS, EDGES, GUARDS, PAIRS, REFERENCE, SYSTEMS
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


BA, GAP = HEADLINES
NAMES = {"onehot-in": "One-hot with A", "onehot-out": "One-hot without A",
         "ordinal-in": "Ordinal with A", "ordinal-out": "Ordinal without A"}
EDGE_NAMES = ("Remove A from one-hot predictors", "Remove A from ordinal predictors",
              "Use ordinal encoding with A included", "Use ordinal encoding with A excluded")
PRIMARY = "experiment-d-primary.tsv"
COLUMNS = ["dataset", "kind", "condition", "reference", "contrast", "tag", "left", "right", "endpoint",
           "planned", "completed", "metric_valid", "completed_metric_undefined", "valid_only", "estimate",
           "lower_95", "upper_95", "valid_only_lower_95", "valid_only_upper_95", "valid_replicates",
           "undefined_replicates", "mean_on_valid", "sample_sd", "median", "quantile_0.025", "quantile_0.975",
           "min", "max", *LABELS, "unavailable_splits", "undefined_reasons", "no_interval_reason",
           "condition_mean_matched", "reference_mean_matched"]


def _rows(report, primary):
    if not primary:
        for c in CONDITIONS:
            data = report["conditions"][c]
            for n in SYSTEMS:
                yield "system", c, n, data["systems"][n]
            for row in data["comparisons"]:
                yield "contrast", c, row["left"], row
        for row in report["edges"]:
            yield "edge", row["condition"], row["left"], row
    for row in report["differences"]:
        yield "did", row["condition"], row["left"], row


def _tsv(reports, *, primary=False):
    output = StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(COLUMNS)
    for report in reports:
        for kind, c, name, row in _rows(report, primary):
            keys = HEADLINES if kind == "did" else ALL_ENDPOINTS
            if row["endpoints"].keys() != set(keys):
                raise ValueError("Incomplete D endpoint inventory")
            for key in keys:
                e = row["endpoints"][key]
                d = e["descriptives"]
                valid_bounds = e["valid_only_interval"] if e["interval"] is None else None
                writer.writerow([
                    report["dataset"], kind, c, row.get("reference"), row.get("contrast"), row.get("tag"),
                    name, row.get("right"), key, 10, d["completed"], d["metric_valid"],
                    d["completed_metric_undefined"], e["valid_only"], e["estimate"],
                    *(e["interval"] or [None, None]), *(valid_bounds or [None, None]),
                    e["valid_replicates"], e["undefined_replicates"], d["mean"], d["sample_sd"], d["median"],
                    d["quantile_0.025"], d["quantile_0.975"], *(d["range"] or [None, None]),
                    *(e["block_values"][s] for s in BLOCKS), ",".join(sorted(row["excluded"])),
                    json.dumps(e["undefined_reasons"], sort_keys=True), e.get("no_interval_reason"),
                    e.get("condition_mean_matched"), e.get("reference_mean_matched")])
    return output.getvalue()


def _validate(ds, r, registration):
    if (r["experiment"] != "D" or r["dataset"] != ds or r["reference"] != REFERENCE
            or r["analysis_snapshot"] != registration["snapshot"] or r["manifest_id"] != registration["manifest_id"]
            or r["split_seeds"] != list(range(2000, 2010)) or (r["training_seed"], r["prediction_seed"]) != (1000, 3000)
            or r["conditions"].keys() != set(CONDITIONS) or r["inputs"].keys() != set(CONDITIONS)):
        raise ValueError(f"Wrong Experiment D binding for {ds}")
    for c, data in r["conditions"].items():
        if (data["systems"].keys() != set(SYSTEMS) or data["policies"].keys() != set(GUARDS)
                or [(i["contrast"], i["tag"], i["left"], i["right"]) for i in data["comparisons"]]
                != [(*pair, *arms) for pair, arms in PAIRS.items()]):
            raise ValueError(f"Wrong D system or comparison inventory for {ds} {c}")
    if ([(i["condition"], i["reference"], i["left"]) for i in r["edges"]]
            != [(*edge, n) for edge in EDGES for n in SYSTEMS]
            or [(i["condition"], i["reference"], i["contrast"], i["tag"], i["left"], i["right"])
                for i in r["differences"]] != [(c, REFERENCE, *k, *v) for c in ALTERNATIVES for k, v in PAIRS.items()]):
        raise ValueError(f"Wrong D edge or contrast change inventory for {ds}")


def _load(folder, name, ds, registration):
    content = (folder / name).read_bytes()
    if name != f"{ds}-d-{sha256(content).hexdigest()[:16]}.json":
        raise ValueError(f"Experiment D checksum mismatch for {ds}")
    report = json.loads(content)
    _validate(ds, report, registration)
    return report


def verified_reports(folder):
    """Read precisely the evidence linked from the four tables, even when older versions coexist."""
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    for ds in DATASETS:
        md = (folder / f"{ds}-d.md").read_text("utf-8")
        names = set(re.findall(r"\]\((" + ds + r"-d-[a-f0-9]{16}\.json)\)", md))
        if len(names) != 1:
            raise ValueError(f"Expected one linked D report for {ds}")
        yield ds, _load(folder, names.pop(), ds, reg)


def verified_primary(folder):
    data = _tsv((report for _, report in verified_reports(folder)), primary=True)
    if (folder / PRIMARY).read_bytes() != data.encode():
        raise ValueError("D primary TSV differs from linked evidence")
    return data


DESIGN = (
    "The design pairs one-hot and ordinal encoding with inclusion or exclusion of the binary protected "
    "attribute **A**. The reference uses one-hot encoding with A. All four conditions use the same ten "
    "splits within each dataset. "
    "Removing A excludes it from the predictors. The group remains available for mitigation and evaluation, "
    "and other predictors can still carry information about it. "
    "[Group definitions](../../research/configs/datasets/README.md) · "
    "[One-hot reference from Experiment B](experiment-b.md)"
)
INFERENCE = (
    "Balanced accuracy (BA) is better when higher. A smaller equalized-odds gap (EO gap) means a smaller "
    "maximum absolute group difference in true-positive or false-positive rates. "
    "Differences are in percentage points. Brackets show pointwise 95% percentile intervals from "
    "10,000 split bootstrap draws (PCG64, seed 4000). The test sets overlap. Intervals describe variation "
    "under this partition procedure with training seed 1000 and prediction seed 3000 fixed. "
    "They provide no simultaneous coverage or estimate of variation across training seeds."
)
RULE = (
    "Each method comparison subtracts the second system from the first on the same split. "
    "**Change** subtracts the reference comparison from the alternative comparison on that split, "
    "then averages over splits where all four outputs exist. A positive BA change or a negative EO gap "
    "change shifts the comparison toward the first system. The individual systems can both get worse."
)
COVERAGE = (
    "A dagger (†) marks an estimate conditional on fewer than ten completed splits. A dash means no value. "
    "At least two completed, metric-valid observations are needed for an interval. Split counts are descriptive. "
    "Failed fits and blocked predictions remain in the evidence even if a guard used a fallback. "
    "Values around 10⁻¹⁴ percentage points can reflect floating-point rounding."
)
COMMAND = [
    "## Reproduction", "",
    "Run in the reference environment on laptop A from the repository root with the saved campaign and "
    "Experiment B reports in place. The first command verifies all inputs before reusing matching estimates. "
    "Add `--recompute` for new bootstrap calculations. The second command checks the linked results and redraws F5.", "",
    "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_d",
    r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_d", "```", "",
]


def _table(headers, rows, text=1):
    return [_row(headers), _row(["---"] * text + ["---:"] * (len(headers) - text)), *map(_row, rows), ""]


def _details(title, headers, rows):
    return [f"<details><summary>{title}</summary>", "", *_table(headers, rows), "</details>", ""]


def _matched(row, key):
    e = row["endpoints"][key]
    if e["estimate"] is None:
        return "—"
    return _number(e["reference_mean_matched"]) + " → " + _number(e["condition_mean_matched"])


def _effect(row):
    return [f"{len(row['paired_splits'])}/10", _summary(row, BA), _summary(row, GAP)]


def _change_row(row):
    return [_comparison(row), f"{len(row['paired_splits'])}/10",
            _matched(row, BA), _summary(row, BA), _matched(row, GAP), _summary(row, GAP)]


def _counts(report):
    systems = [row["accounting"] for cond in report["conditions"].values() for row in cond["systems"].values()]
    within = [row for cond in report["conditions"].values() for row in cond["comparisons"]]
    return [f"{sum(i['completed'] for i in systems):,}/1,280",
            *(f"{sum(len(r['paired_splits']) for r in records):,}/{m}"
              for records, m in [(within, "1,560"), (report["edges"], "1,280"), (report["differences"], "1,170")]),
            sum(i["failed_fits"] for i in systems), sum(i["blocked"] for i in systems)]


def _diagnostics(report):
    failed, constant, policies = [], [], []
    for c in CONDITIONS:
        data = report["conditions"][c]
        for n, row in data["systems"].items():
            if row["excluded"]:
                counts = row["accounting"]
                failed.append([NAMES[c], n, counts["failed_fits"], counts["blocked"],
                               ", ".join(f"s{int(s)-2000}" for s in sorted(row["excluded"]))])
            if row["events"]["near_constant_predictions"]["numerator"]:
                constant.append([NAMES[c], n, _frequency(row["events"]["constant_predictions"]),
                                 _frequency(row["events"]["near_constant_predictions"]),
                                 _summary(row, BA, signed=False), _summary(row, GAP, signed=False)])
        for name in GUARDS:
            p = data["policies"][name]
            policies.append([NAMES[c], name, *(_frequency(p[k]) for k in
                             ("acceptance", "fallback", "deterioration", "selected_fallback_failure"))])
    lines = ["## Failures and constant predictions", ""]
    if failed:
        lines += _table(["Condition", "System", "Failed fits", "Blocked", "Unavailable splits"], failed, 2)
    else:
        lines += ["All 1,280 system outputs were available.", ""]
    if report["dataset"] == "adult":
        e = report["conditions"]["ordinal-in"]["systems"]["CEO(B-LR)"]["endpoints"]
        counts = [f"{e[f'group_{g}.predicted_favorable']['block_values']['2007']:,}/"
                  f"{e[f'group_{g}.n']['block_values']['2007']:,}" for g in (0, 1)]
        lines += [f"On s7, CEO(B-LR) with ordinal encoding and A produced favorable decisions for {counts[0]} "
                  f"rows in group 0 and {counts[1]} in group 1. The disparate impact ratio was zero. "
                  "Precision in group 0 and the log ratio were undefined. Group 0 precision has a conditional "
                  f"interval from {e['group_0.precision']['valid_replicates']:,} valid draws out of 10,000. "
                  "The log ratio has no interval because one split had a zero selection rate.", ""]
    if constant:
        lines += ["Near-constant includes constant predictions. Fewer than 2% of rows received the less frequent "
                  "decision. BA and EO gap are percentages over all completed splits of each listed system.", ""]
        lines += _table(["Condition", "System", "Constant", "Near constant", "BA", "EO gap"], constant, 2)
    else:
        lines += ["No completed system had constant or near-constant test decisions.", ""]
    lines += ["## Validation policies", "",
              "Guard[t] uses CEO(ADB) or its reweighted forest fallback. The threshold t specifies the minimum "
              "validation rows per group. OFF is raw CEO(ADB), including failures. A deterioration on acceptance "
              "means lower BA or a wider EO gap on test data than the fallback. Failed fallbacks use selected "
              "fallbacks as the denominator. Thresholds reuse the same outputs.", ""]
    if report["dataset"] == "german":
        lines += ["The smaller validation group always has 38 rows. Thresholds 50 and 100 force fallback. "
                  "Under both ordinal conditions the raw candidate failed on every split, so no threshold "
                  "could accept it.", ""]
    return lines + _table(["Condition", "Guard", "Accepted", "Fallback", "Worse on acceptance", "Failed fallback"],
                          policies, 2)


def _dataset(report, filename):
    ds = report["dataset"]
    lines = [f"# {DATASET_NAMES[ds]} · Experiment D", "",
             f"[Overview](experiment-d.md) · [Changes by method](../figures/{ds}-d-changes.png) · "
             f"[All endpoints and splits]({ds}-d-endpoints.tsv) · [Estimates and campaign receipts]({filename})", "",
             DESIGN, "", INFERENCE, "", COVERAGE, "", METHODS, "",
             "## Changes in method comparisons", "", RULE, "",
             "Arrows show the reference and alternative differences on exactly the matched splits. "
             "The reference is one-hot encoding with A. The table below each heading covers C1–C7.", ""]
    for c in ALTERNATIVES:
        rows = [_change_row(r) for r in report["differences"] if r["condition"] == c]
        lines += _details(NAMES[c], ["Comparison", "Splits", "BA, ref → alt", "BA change",
                                     "EO gap, ref → alt", "EO gap change"], rows)
    lines += ["## Changes to individual systems", "",
              "Each edge changes one factor. Removing A subtracts the included condition from the excluded condition. "
              "Changing encoding subtracts one-hot from ordinal. Both outputs must exist for that split. "
              "[All four edges across datasets](../figures/experiment-d-edges.png)", ""]
    for (c, ref), label in zip(EDGES, EDGE_NAMES):
        rows = [[r["left"], *_effect(r)] for r in report["edges"] if (r["condition"], r["reference"]) == (c, ref)]
        lines += _details(label, ["System", "Splits", "BA change", "EO gap change"], rows)
    lines += _diagnostics(report)
    lines += ["## Within each condition", "",
              "Single-system means are percentages over each system’s completed splits. Method differences "
              "are percentage points over pairs. Joint improvement requires a smaller EO gap and at most two "
              "points of BA loss. Recall loss means either group's recall fell by more than two points. "
              "Both events can occur on one split.", ""]
    for c in CONDITIONS:
        condition = report["conditions"][c]
        systems = []
        for n in SYSTEMS:
            item = condition["systems"][n]
            systems.append([n, f"{item['accounting']['completed']}/10", _summary(item, BA, signed=False),
                            _summary(item, GAP, signed=False), _frequency(item["events"]["constant_predictions"]),
                            _frequency(item["events"]["near_constant_predictions"])])
        lines += _details(NAMES[c] + " · 32 system means", ["System", "Runs", "BA", "EO gap", "Constant",
                                                          "Near constant"], systems)
        rows = [[_comparison(r), *_effect(r), _frequency(r["events"]["joint_improvement"]),
                 _frequency(r["events"]["recall_deterioration"])] for r in condition["comparisons"]]
        lines += _details(NAMES[c] + " · 39 comparisons", ["Comparison", "Pairs", "BA", "EO gap", "Joint",
                                                         "Recall loss"], rows)
    lines += ["## Reading the supplement", "",
              f"The [endpoint file]({ds}-d-endpoints.tsv) contains all 80 endpoints for system means, comparisons "
              "and edges, plus both co-primary endpoints for changes in comparisons (`did`). Values retain the "
              "original scale. Blank fields are unavailable. Columns s0 to s9 refer to seeds 2000–2009. "
              "The two matched means give the components of each change in a comparison.", "",
              "A split with an undefined metric stays in the bootstrap population. Draws containing it are invalid. "
              "When only some draws are valid, bounds appear only in the valid-only columns. Log-DI requires "
              "positive selection rates throughout. Descriptives use metric-valid values. The JSON records "
              "input checksums, reasons for missing splits, zero-rate cases and decision sources. "
              "Brier scores for EG are undefined because EG scores describe decision probabilities.", "", *COMMAND]
    return "\n".join(lines)


def _overview(reports):
    lines = [
        "# Experiment D · Does the method comparison depend on the predictors?", "",
        "[Registered design](../../research/analysis_plan.md#6-procedures-by-experiment) · "
        "[Figure 5 · Four changes to individual systems](../figures/experiment-d-edges.png) · "
        f"[All changes in comparisons by split]({PRIMARY})", "", DESIGN, "", INFERENCE, "", RULE, "",
        "## T6 · Coverage across the four conditions", "",
        "Each dataset has 32 systems, 39 comparisons and ten splits per condition. An edge changes one "
        "factor for a single system. Each of the three alternatives also has 39 comparisons against the reference. "
        "Counts below include the shared Experiment B reference once.", ""]
    rows = []
    for ds, r in reports.items():
        rows.append([f"[{DATASET_NAMES[ds]}]({ds}-d.md)", f"[F5](../figures/{ds}-d-changes.png)",
                     f"[TSV]({ds}-d-endpoints.tsv)", *_counts(r)])
    lines += _table(["Dataset", "Changes", "All endpoints", "Systems", "Within-condition pairs", "Edges",
                     "Four-way matches", "Failed fits", "Blocked predictions"], rows, 3)
    counts = [len(row["paired_splits"]) for r in reports.values() for row in r["differences"]]
    lines += [f"Of {len(counts)} changes in comparisons, **{counts.count(10)} have all ten splits**, "
              f"{sum(0 < n < 10 for n in counts)} have partial coverage, and {counts.count(0)} have none. "
              "All missing outputs trace to failed calibrated equalized odds (CEO) fits. On German Credit "
              "CEO after adversarial debiasing failed on all ten splits under both ordinal conditions. "
              "On Adult Census, CEO after baseline logistic regression failed on splits s3 and s9 "
              "under ordinal encoding with A.", "", COVERAGE, "",
              "## What changes when the baseline model loses access to A?", "",
              "For baseline logistic regression with one-hot encoding, excluding A widened the average EO gap "
              "on COMPAS and narrowed it on the other three datasets. All four BA intervals included zero. "
              "Each row changes one input to the same model family on ten paired splits.", ""]
    rows = []
    for ds, attribute in zip(DATASETS, ("Age > 25", "Race", "Sex", "Race"), strict=True):
        edge, = [r for r in reports[ds]["edges"] if r["left"] == "B-LR" and r["condition"] == "onehot-out"]
        rows.append([DATASET_NAMES[ds], attribute, *_effect(edge)])
    lines += _table(["Dataset", "A", "Splits", "BA change", "EO gap change"], rows, 2)
    lines += ["## How much does reweighing narrow the gap on COMPAS?", "",
              "With one-hot encoding, removing the race indicator reduced the gap advantage of reweighing "
              "in every model family. In logistic regression the reduction was almost entirely lost. "
              "Each row compares reweighted training with the corresponding baseline on all ten splits. "
              "A positive gap change means the gap difference became less favorable to reweighing.", ""]
    changes = [row for row in reports["compas"]["differences"]
               if row["contrast"] == "C1" and row["condition"] == "onehot-out"]
    lines += _table(["Model", "BA, with → without A", "BA change", "EO gap, with → without A", "EO gap change"],
                    [[r["tag"], *_change_row(r)[2:]] for r in changes])
    edges = {r["left"]: r for r in reports["compas"]["edges"] if r["condition"] == "onehot-out"}
    lines += [f"For the baseline logistic model, removing A changed the EO gap by {_summary(edges['B-LR'], GAP)} "
              f"points. For the reweighted model, it changed the gap by {_summary(edges['RW-LR'], GAP)} points. "
              "The difference between these two changes explains the first row. LR denotes logistic regression "
              "and RF denotes random forest. "
              "[COMPAS results and guard decisions](compas-d.md) · [Cohort limitations](compas-d21.md)", "",
              "## When does a smaller gap reflect a constant decision?", ""]
    german = reports["german"]["conditions"]
    adb = german["ordinal-out"]["systems"]["ADB"]
    constant = adb["events"]["constant_predictions"]["numerator"]
    if constant != 10 or adb["endpoints"]["selection_rate"]["estimate"] != 1:
        raise ValueError("German constant-decision example is inconsistent with the saved evidence")
    lines += ["With ordinal predictors and the age indicator excluded, German Credit’s adversarial model "
              "predicted the favorable outcome for every test row on all ten splits. Both groups had "
              "true-positive and false-positive rates of 100%. This yields **zero EO gap and 50% BA**. "
              "The following table compares adversarial debiasing (ADB) with its neural control (NN).", ""]
    rows = []
    for c in CONDITIONS:
        condition = german[c]
        comp, = [r for r in condition["comparisons"] if r["contrast"] == "C2"]
        arm = condition["systems"]["ADB"]
        rows.append([NAMES[c], _frequency(arm["events"]["constant_predictions"]),
                     _summary(arm, BA, signed=False), _summary(arm, GAP, signed=False),
                     _summary(comp, BA), _summary(comp, GAP)])
    lines += _table(["Predictors", "Constant ADB", "ADB BA (%)", "ADB EO gap (%)", "BA, ADB − NN",
                     "EO gap, ADB − NN"], rows)
    lines += ["## How did the comparison with the neural control change?", "",
              "Arrows show ADB minus NN under the reference condition and under each alternative. "
              "All twelve changes use the same ten split identities within each dataset. "
              "On Taiwan Credit, removing the sex indicator from one-hot predictors brought the gap "
              "difference close to zero. On Adult Census the gap advantage in the reference condition "
              "also diminished when both encoding and access changed.", ""]
    rows = [[DATASET_NAMES[ds], NAMES[r["condition"]], *_change_row(r)[2:]]
            for ds, report in reports.items() for r in report["differences"] if r["contrast"] == "C2"]
    lines += _table(["Dataset", "Alternative", "BA, ref → alt", "BA change", "EO gap, ref → alt", "EO gap change"],
                    rows, 2)
    lines += ["## Did validation acceptance protect against worse test performance?", "",
              "The guard chooses between CEO after ADB and a reweighted random forest. The entries show "
              "how often an accepted candidate had lower BA or a larger EO gap than the forest, divided by "
              "the number accepted. Thresholds 0 and 25 gave the same counts. At 50 and 100, the smaller "
              "German validation group of 38 always forced fallback. Counts elsewhere were unchanged. "
              "A dash means the guard accepted no candidate.", ""]
    rows = []
    for ds, report in reports.items():
        rates = []
        for c in CONDITIONS:
            policies = report["conditions"][c]["policies"]
            outcome = policies["Guard[0]"]["deterioration"]
            if any(policies[n]["deterioration"] != outcome for n in (GUARDS[:2] if ds == "german" else GUARDS)):
                raise ValueError("Guard results differ across the grouped thresholds")
            rates.append(_frequency(outcome))
        rows.append([DATASET_NAMES[ds], *rates])
    lines += _table(["Dataset at thresholds 0 and 25", *(NAMES[c] for c in CONDITIONS)], rows)
    lines += ["Each dataset page gives the full C1–C7 "
              "results and all four edges, with failure and guard accounting. Downloads preserve the "
              "original metric scale, including undefined values and valid bootstrap counts. "
              "The guard threshold and fallback analyses are also available for "
              "[Experiment A](experiment-a-c7.md) and [Experiment B](experiment-b.md).", "", *COMMAND]
    return "\n".join(lines)


def publish(reports, folder):
    if set(reports) != set(DATASETS):
        raise ValueError("Expected four D reports")
    _, registration = verified_ledger(FROZEN, require_frozen=True)
    ordered = {}
    for ds in DATASETS:
        report, filename = reports[ds]
        if _load(folder, filename, ds, registration) != report:
            raise ValueError(f"Saved D evidence changed for {ds}")
        ordered[ds] = report
    for ds, report in ordered.items():
        atomic_write(folder / f"{ds}-d-endpoints.tsv", _tsv([report]).encode())
        atomic_write(folder / f"{ds}-d.md", _dataset(report, reports[ds][1]).encode())
    atomic_write(folder / PRIMARY, _tsv(ordered.values(), primary=True).encode())
    index = folder / "experiment-d.md"
    atomic_write(index, _overview(ordered).encode())
    return index
