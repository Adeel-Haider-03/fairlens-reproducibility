"""Publish F1's pointwise intervals, coverage and complete matched-seed data."""
import csv
from hashlib import sha256
from io import StringIO
import json
from statistics import mean

from scripts.b_tables import _number
from scripts.d_tables import _table
from scripts.experiment_a_f1 import BA, GAP, DATASETS, PAIRS, SEEDS, VIEWS, _content, _linked, stem
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


TSV = "experiment-a-f1.tsv"
TITLE = {
    "C1": "Reweighing versus baseline training",
    "C2": "Adversarial debiasing versus the neural control",
    "C3": "Resampling for adversarial debiasing",
    "C4": "Exponentiated Gradient versus its model family",
    "C5": "Postprocessors versus their own parents",
    "C6": "CEO versus TO on the same parent",
    "C7": "Validation guard versus the raw candidate and fallback",
}


def _validate(ds, report, reg):
    if (report["dataset"] != ds or report["experiment"] != "A" or report["figure"] != "F1"
            or report["analysis_snapshot"] != reg["snapshot"] or report["manifest_id"] != reg["manifest_id"]
            or report["training_seeds"] != list(SEEDS) or report["split"] != "s0"
            or (report["split_seed"], report["prediction_seed"], report["sampler_seed"]) != (2000, 3000, 5000)
            or len(report["comparisons"]) != 39):
        raise ValueError(f"Unexpected F1 design for {ds}")
    for row, (key, arms) in zip(report["comparisons"], PAIRS.items(), strict=True):
        src = row["source"]
        paired = row["paired_seeds"]
        if ((row["contrast"], row["tag"]) != key or (row["left"], row["right"]) != arms
                or src["file"] != f"{stem(ds, *key)}-{src['sha256'][:16]}.json"
                or paired != [s for s in SEEDS if str(s) not in row["excluded"]]
                or row["valid_only_due_to_run_failures"] != bool(row["excluded"])
                or row["verified_fixed"] != bool(row["fixed_reason"])
                or row["endpoints"].keys() != HEADLINES.keys()):
            raise ValueError(f"Unexpected F1 pair or source for {ds} {key}")
        for e in row["endpoints"].values():
            val = e["block_values"]
            signs = e["direction"]
            observed = [val[str(s)] for s in paired]
            if (set(val) != set(map(str, SEEDS)) or val.keys() != signs.keys()
                    or [s for s in SEEDS if val[str(s)] is not None] != paired
                    or e["estimate"] != (mean(observed) if observed else None) or e["metric_valid"] != len(paired)
                    or (row["verified_fixed"] and (len(set(observed)) != 1 or len(paired) != len(SEEDS)))
                    or any(signs[str(s)] is not None for s in SEEDS if s not in paired)
                    or any(signs[str(s)] not in (-1, 0, 1) or
                           (abs(val[str(s)]) > 1e-15 and signs[str(s)] != (1 if val[str(s)] > 0 else -1)) for s in paired)
                    or any(list(signs.values()).count(i) != e[k] for i, k in ((1, "positive"), (-1, "negative"), (0, "ties")))):
                raise ValueError(f"Inconsistent F1 values or directions for {ds} {key}")
            for view in VIEWS:
                v = e[view]
                if (v["valid_replicates"] + v["undefined_replicates"] != (10000 if len(paired) >= 2 else 0)
                        or (v["interval"] is not None) != (v["valid_replicates"] == 10000)):
                    raise ValueError(f"Inconsistent F1 interval status for {ds} {key}")


def verified_reports(folder):
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    for ds in DATASETS:
        r, _ = _linked(folder, f"{ds}-a-f1")
        _validate(ds, r, reg)
        yield ds, r


def _bounds(row, e, view):
    if view == "fixed_test" and row["verified_fixed"]:
        return None
    return e[view]["interval"]


def _tsv(reports):
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    fields = ["contrast", "tag", "left", "right"]
    writer.writerow(["dataset", *fields, "endpoint", "paired", "verified_fixed", "fixed_reason",
                     "valid_only_due_to_run_failures", "estimate", "fixed_lower_95", "fixed_upper_95",
                     "combined_lower_95", "combined_upper_95", "sample_sd", "min", "quantile_0.025",
                     "median", "quantile_0.975", "max", "negative", "zero", "positive",
                     "fixed_valid_replicates", "combined_valid_replicates", *SEEDS,
                     "exclusions", "comparison_evidence", "sha256"])
    for ds, r in reports.items():
        for row in r["comparisons"]:
            for k in HEADLINES:
                e = row["endpoints"][k]
                lower, upper = e["range"] or (None, None)
                writer.writerow([ds, *(row[f] for f in fields), k, len(row["paired_seeds"]), row["verified_fixed"],
                                 row["fixed_reason"], row["valid_only_due_to_run_failures"], e["estimate"],
                                 *(_bounds(row, e, "fixed_test") or (None, None)),
                                 *(_bounds(row, e, "combined") or (None, None)), e["sample_sd"], lower,
                                 e["quantile_0.025"], e["median"], e["quantile_0.975"], upper,
                                 e["negative"], e["ties"], e["positive"],
                                 *(e[v]["valid_replicates"] for v in VIEWS),
                                 *(e["block_values"][str(s)] for s in SEEDS),
                                 json.dumps(row["excluded"], sort_keys=True), row["source"]["file"], row["source"]["sha256"]])
    return out.getvalue()


DESIGN = (
    "Experiment A varies training seeds 1000–1029 on split s0. Prediction seed 3000 and the original "
    "guard decisions stay fixed. Resampling methods share sampler seed 5000. Each difference subtracts "
    "the second system from the first on the same training seed. The units are percentage points. "
    "Positive balanced accuracy (BA) differences and negative equalized-odds gap differences favor the first "
    "system. The gap is the larger absolute group difference in true-positive or false-positive rates."
)
VIEWS_TEXT = (
    "Both views use the same paired mean. **Fixed test** resamples training-seed pairs on the original "
    "test rows. **Combined** also resamples the test set within group and outcome, applying the same "
    "draw to every system and seed in a replicate. Adult Census uses whole duplicate blocks. "
    "The original fits and validation choices remain fixed in each draw. Neither view varies the training "
    "sample or partition. Both use 10,000 draws and pointwise 95% percentile intervals (PCG64, seed 4000)."
)
FIXED_TEXT = (
    "**Fixed** marks a single conditional difference from two verified training-seed-invariant logistic "
    "paths at prediction seed 3000. **Forced** marks a zero difference when validation support requires "
    "the guard to copy the comparator. In both cases the combined column still shows test resampling. "
    "A point interval on any other row records zero spread in the sampled values. Identical observations "
    "alone do not prove invariance."
)
METHODS = (
    "B and RW indicate baseline and reweighted training, LR logistic regression and RF random forest. "
    "NN is the neural control and ADB adversarial debiasing. RRS and URS use weighted and uniform "
    "resampling. EG is Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. "
    "Parentheses identify the fitted parent. Guard thresholds specify the minimum validation count per group."
)
REPRODUCTION = [
    "## Reproduction", "",
    "Use the reference environment with the saved campaign, linked A main comparisons and reliability "
    "reports, and Experiment B results. The first command replays the co-primary intervals and checks "
    "them against the linked evidence. The second redraws the four figures from the verified F1 reports.", "",
    "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_a_f1",
    r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f1", "```", "",
]


def _label(ds, row):
    link = stem(ds, row["contrast"], row["tag"]) + ".md"
    return f"[{row['left']} − {row['right']}]({link})"


def _interval(row, key, view):
    if view == "fixed_test" and row["verified_fixed"]:
        return "Forced" if row["fixed_reason"] == "forced fallback" else "Fixed"
    e = row["endpoints"][key][view]
    bounds = e["interval"] or e["valid_only_interval"]
    if not bounds:
        return "—"
    suffix = "" if e["interval"] else f" ({e['valid_replicates']:,} valid draws)"
    return f"[{_number(bounds[0])}, {_number(bounds[1])}]" + suffix


def _cells(row, key):
    e = row["endpoints"][key]
    return [_number(e["estimate"]), *(_interval(row, key, v) for v in VIEWS)]


def _dataset(r, name):
    ds = r["dataset"]
    rows = r["comparisons"]
    test = rows[0]["test_resampling"]["combined"]
    lines = [
        f"# {DATASET_NAMES[ds]} · Experiment A paired differences", "",
        f"[F1 overview](experiment-a-f1.md) · [Full figure](../figures/{ds}-a-f1.png) · "
        f"[All matched seed values]({TSV}) · [Evidence and exclusions]({name})", "",
        DESIGN, "", VIEWS_TEXT, "",
        f"The test set contains {test['observation_count']:,} rows in {test['distinct_sampling_units']:,} "
        "sampling units. Group 0 has " + f"{test['observed_row_counts'][0]:,} adverse and "
        f"{test['observed_row_counts'][1]:,} favorable outcomes. Group 1 has {test['observed_row_counts'][2]:,} "
        f"adverse and {test['observed_row_counts'][3]:,} favorable outcomes.", "", FIXED_TEXT, "", METHODS, ""]
    partial = [row for row in rows if row["excluded"]]
    if partial:
        lines += ["A dagger (†) marks a valid-only comparison. Each mean and interval uses the available pairs. "
                  "A failed CEO fit can remove a pair from several comparisons. This includes a comparison "
                  "against the raw candidate when the guard returned its fallback.", "",
                  *_table(["Comparison", "Available", "Excluded training seeds"],
                          [[_label(ds, row), len(row["paired_seeds"]), ", ".join(sorted(row["excluded"]))]
                           for row in partial])]
    else:
        lines += ["All 39 comparisons have 30 matched seeds.", ""]
    lines += [f"![{DATASET_NAMES[ds]} paired training-seed distributions and pointwise intervals]"
              f"(../figures/{ds}-a-f1.png)", "", "## Means and intervals by comparison", "",
              "Each row links to the original comparison, including its marginal results and secondary endpoints. "
              "The two interval columns for each metric refer to its mean. A dash indicates an unavailable result.", ""]
    for contrast, label in TITLE.items():
        rows_c = []
        for row in rows:
            if row["contrast"] == contrast:
                mark = " †" if row["excluded"] else ""
                rows_c.append([_label(ds, row), f"{len(row['paired_seeds'])}/30" + mark,
                               *_cells(row, BA), *_cells(row, GAP)])
        lines += [f"### {contrast} · {label}", "",
                  *_table(["Comparison", "Pairs", "BA", "Fixed test", "Combined", "EO gap", "Fixed test", "Combined"],
                          rows_c)]
    return "\n".join(lines + REPRODUCTION)


def _varying(e):
    return e["range"] is not None and e["range"][1] - e["range"][0] > 1e-12


def _crosses(e, view):
    bounds = e[view]["interval"]
    if bounds is None:
        raise ValueError("F1 zero-coverage counts require complete intervals")
    return bounds[0] <= 0 <= bounds[1]


def _width(e, view):
    lower, upper = e[view]["interval"]
    return upper - lower


def _overview(reports):
    adult, = [r for r in reports["adult"]["comparisons"] if r["tag"] == "to-nn"]
    gap = adult["endpoints"][GAP]
    if (gap["negative"] != 30 or _crosses(gap, "fixed_test") or not _crosses(gap, "combined")):
        raise ValueError("Adult Census reference comparison changed")
    lines = [
        "# F1 · How much did the paired results vary across training seeds?", "",
        f"[All 30 seed positions, both intervals and exclusions]({TSV}) · "
        "[Reliability events](experiment-a-reliability.md) · "
        "[Registered comparisons](../../research/analysis_plan.md#5-comparison-family)", "",
        "**On Adult Census, threshold optimization narrowed the neural control’s equalized-odds gap on all "
        "30 training seeds. The combined interval still included zero.** "
        f"The reductions ranged from {-100*gap['range'][1]:.2f} to {-100*gap['range'][0]:.2f} percentage points "
        "on the original test rows. Reusing those rows makes it possible to see consistent differences across "
        "seeds even when the estimate is sensitive to which observations are in the test sample.", "",
        DESIGN, "", VIEWS_TEXT, "",
        "### [Adult Census · Threshold optimization minus its neural parent](adult-a-c5-to-nn.md)", "",
        *_table(["Metric", "Lower / tied / higher", "Mean", "Fixed test 95%", "Combined 95%"],
                [[label, f"{e['negative']} / {e['ties']} / {e['positive']}", *_cells(adult, k)]
                 for k, label in HEADLINES.items() for e in [adult["endpoints"][k]]]),
        "The first column of counts gives the direction of the difference across seeds. A lower gap "
        "benefits the first model. A lower BA is an accuracy loss.", "",
        "## Figures and coverage", "",
        "Each figure shows all 39 main comparisons. Points represent paired training-seed differences. "
        "The intervals describe the mean difference. The dataset tables link every row to its original "
        "C1–C7 analysis. Counts include repeated uses of the same parent or fallback.", ""]
    coverage, changes = [], []
    for ds, r in reports.items():
        rows = r["comparisons"]
        pairs = sum(len(x["paired_seeds"]) for x in rows)
        full = sum(len(x["paired_seeds"]) == len(SEEDS) for x in rows)
        partial = sum(0 < len(x["paired_seeds"]) < len(SEEDS) for x in rows)
        coverage.append([f"[{DATASET_NAMES[ds]}](../figures/{ds}-a-f1.png)", f"[C1–C7]({ds}-a-f1.md)",
                         f"{pairs:,}/1,170", full, partial, len(rows) - full - partial])
        counts = []
        for k in HEADLINES:
            values = [x["endpoints"][k] for x in rows]
            counts += [sum(e["positive"] > 0 and e["negative"] > 0 for e in values),
                       sum(_varying(e) for e in values)]
        changes.append([DATASET_NAMES[ds], *counts])
    lines += _table(["Figure", "Tables", "Matched seeds", "Complete", "Partial", "Unavailable"], coverage, 2)
    lines += [
        "German Credit had 32 failed CEO fits. Each blocked one prediction. Shared comparisons lost 68 "
        "seed pairs in total, leaving 13 to 29 pairs in the ten affected comparisons. Results for those "
        "comparisons are conditional on successful pairs. The raw CEO result remains unavailable at a failed "
        "seed even when the guard returns a fallback. [German exclusions](german-a-f1.md)", "",
        "## How often did the direction change?", "",
        "A comparison has both signs when at least one seed has a positive difference and another has a "
        "negative difference. The varying columns also count differences that changed size while keeping "
        "the same sign. Each dataset contributes 39 comparisons for each metric.", ""]
    changes.append(["**Total**", *(sum(row[i] for row in changes) for i in range(1, 5))])
    lines += _table(["Dataset", "BA both signs", "BA varying", "Gap both signs", "Gap varying"], changes)
    lines += [
        "## What changed when the test rows were resampled?", "",
        "The next counts use only comparisons with varying differences on the indicated metric. "
        "They describe pointwise intervals. The comparisons share data and systems and are not independent "
        "tests. No simultaneous coverage or confirmatory claim is intended.", ""]
    counts = []
    wider = 0
    for k, label in HEADLINES.items():
        values = [x["endpoints"][k] for r in reports.values() for x in r["comparisons"] if _varying(x["endpoints"][k])]
        counts.append([label, len(values), sum(not _crosses(e, "fixed_test") for e in values),
                       sum(not _crosses(e, "combined") for e in values),
                       sum(not _crosses(e, "fixed_test") and _crosses(e, "combined") for e in values)])
        wider += sum(_width(e, "combined") > _width(e, "fixed_test") for e in values)
    lines += _table(["Metric", "Varying", "Fixed test excludes 0", "Combined excludes 0", "Only fixed test excludes 0"], counts)
    lines += [
        f"The combined interval was wider in {wider} of {sum(r[1] for r in counts)} cases. "
        f"In {sum(r[4] for r in counts)} cases it included zero even though the fixed-test interval excluded "
        "zero. These counts describe this campaign on split s0.", "",
        "## Repeated and fixed values", "", FIXED_TEXT, "",
        "Nine comparisons per dataset have verified invariant paths. On German Credit, the validation "
        "comparison group has 38 rows, so thresholds 50 and 100 force the guard to use RW-RF. Both "
        "differences against that same fallback are exactly zero.", "",
        "The reweighting comparisons for XGBoost and LightGBM repeated the same differences across the "
        "30 seeds in each dataset. On Taiwan Credit and Adult Census all four guards selected CEO(ADB) "
        "every time, giving zero differences against the candidate. These are observations about this sample "
        "of seeds. The LR and forced-fallback classifications do not apply to them.", "",
        "## Reading the download", "",
        "The TSV gives differences and bounds on the original scale. Multiply by 100 for percentage points. "
        "Columns 1000–1029 retain the evaluator’s floating-point results. Blank seed cells correspond to "
        "explicit exclusions. Sign counts use exact ratios of confusion counts, so floating-point noise "
        "at a tie does not create a directional change. JSON distinct-value counts use the stored floating-point "
        "values. The TSV omits fixed-test bounds for proven single values. The JSON retains the numerical "
        "bootstrap checks, paired seed IDs, guard summaries and checksums of the original analyses.", "",
        *REPRODUCTION]
    return "\n".join(lines)


def publish(reports, folder):
    if set(reports) != set(DATASETS):
        raise ValueError("Expected all four F1 datasets")
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    ordered = {}
    for ds in DATASETS:
        r, name = reports[ds]
        content = _content(r)
        if name != f"{ds}-a-f1-{sha256(content).hexdigest()[:16]}.json" or (folder / name).read_bytes() != content:
            raise ValueError(f"F1 evidence changed for {ds}")
        _validate(ds, r, reg)
        ordered[ds] = r
    files = {f"{ds}-a-f1.md": _dataset(r, reports[ds][1]) for ds, r in ordered.items()}
    files[TSV] = _tsv(ordered)
    files["experiment-a-f1.md"] = _overview(ordered)
    for name, value in files.items():
        atomic_write(folder / name, value.encode())
    return folder / "experiment-a-f1.md"
