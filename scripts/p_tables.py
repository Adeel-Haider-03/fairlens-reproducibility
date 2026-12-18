"""Publish Experiment P (T4), including every planned prediction seed, exclusion and event."""
import csv
from hashlib import sha256
from io import StringIO
import json
import re

from research.registry import CORE
from scripts.b_tables import _number, _summary
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from scripts.d_tables import _table
from scripts.experiment_p import DATASETS, METRICS, PAIRS, SEEDS, SYSTEMS, _indicator
from scripts.p_events import BA, GAP, JOINT, LOSS
from scripts.reliability_tables import _cell
from scripts.reproduce import DATASET_NAMES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


CHART = "../figures/experiment-p-spread.png"
EVENT_TSV = "experiment-p-events.tsv"
DIFF_TSV = "experiment-p-differences.tsv"
PRIMARY_TSV = "experiment-p-primary.tsv"
KEYS = ["dataset", "contrast", "tag", "left", "right"]
COUNTS = ["planned_fits", "attempted_fits", "completed_fits", "failed_fits", "blocked_fits", "attempted", "failed", "blocked"]


def _load(folder, ds, name, reg):
    data = (folder / name).read_bytes()
    if name != f"{ds}-p-{sha256(data).hexdigest()[:16]}.json":
        raise ValueError(f"P evidence checksum differs for {ds}")
    r = json.loads(data)
    if (r["dataset"] != ds or r["experiment"] != "P" or r["report_version"] != 1
            or r["analysis_snapshot"] != reg["snapshot"] or r["manifest_id"] != reg["manifest_id"]
            or r["view"] != "fixed_fit" or r["prediction_seeds"] != list(SEEDS)
            or (r["split_seed"], r["training_seed"], r["fixed_comparator_seed"]) != (2000, 1000, 3000)
            or not r["include_protected"] or r["encoding"] != "onehot"
            or set(r["systems"]) != set(SYSTEMS) or r["systems"].keys() != r["inputs"].keys()
            or set(r["fixed_comparators"]) != set(CORE) or r["fixed_inputs"].keys() != r["fixed_comparators"].keys()
            or len(r["comparisons"]) != len(PAIRS)):
        raise ValueError(f"Incompatible P design for {ds}")
    for n in SYSTEMS:
        row, items = r["systems"][n], r["inputs"][n]
        if (set(items) != set(map(str, SEEDS)) or set(row["endpoints"]) != set(ALL_ENDPOINTS)
                or row["completed_seeds"] != [s for s in SEEDS if items[str(s)]["prediction_status"] == "completed"]
                or row["accounting"]["completed"] != len(row["completed_seeds"])):
            raise ValueError(f"Unexpected P inventory for {ds} {n}")
    for row, (pair, arms) in zip(r["comparisons"], PAIRS.items(), strict=True):
        if (row["contrast"], row["tag"]) != pair or (row["left"], row["right"]) != arms:
            raise ValueError(f"Incompatible P comparison for {ds}")
    return r


def verified_reports(folder):
    """Read only the linked, checksum-verified evidence files."""
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    for ds in DATASETS:
        text = (folder / f"{ds}-p.md").read_text("utf-8")
        names = set(re.findall(r"\]\((" + ds + r"-p-[a-f0-9]{16}\.json)\)", text))
        if len(names) != 1:
            raise ValueError(f"Expected one linked P evidence file for {ds}")
        yield ds, _load(folder, ds, names.pop(), reg)


def _tsv(reports, *, primary=False):
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["dataset", "system", "endpoint", "planned", "completed", "metric_valid", "completed_metric_undefined",
                     "valid_only", "estimate", "lower_95", "upper_95", "valid_only_lower_95", "valid_only_upper_95",
                     "valid_replicates", "undefined_replicates", "mean_on_valid", "sample_sd", "median",
                     "quantile_0.025", "quantile_0.975", "min", "max", *SEEDS, "unavailable_seeds",
                     "undefined_reasons", "no_interval_reason", *COUNTS, "distinct_score_vectors",
                     "distinct_decision_vectors", "rows_with_observed_decision_changes", "score_semantics"])
    for r in reports:
        for n in SYSTEMS:
            row = r["systems"][n]
            stability = row["stability"]
            for key in (BA, GAP) if primary else ALL_ENDPOINTS:
                entry = row["endpoints"][key]
                d = entry["descriptives"]
                conditional = entry["valid_only_interval"] if entry["interval"] is None else None
                writer.writerow([r["dataset"], n, key, len(SEEDS), d["completed"], d["metric_valid"],
                                 d["completed_metric_undefined"], entry["valid_only"], entry["estimate"],
                                 *(entry["interval"] or [None, None]), *(conditional or [None, None]),
                                 entry["valid_replicates"], entry["undefined_replicates"], d["mean"], d["sample_sd"],
                                 d["median"], d["quantile_0.025"], d["quantile_0.975"], *(d["range"] or [None, None]),
                                 *(entry["block_values"][str(s)] for s in SEEDS), ",".join(sorted(row["excluded"])),
                                 json.dumps(entry["undefined_reasons"], sort_keys=True), entry.get("no_interval_reason"),
                                 *(row["accounting"][k] for k in COUNTS), stability["distinct_score_vectors"],
                                 stability["distinct_decision_vectors"], stability["rows_with_observed_decision_changes"],
                                 ",".join(sorted(set(row["score_semantics"].values())))])
    return out.getvalue()


def _events(reports):
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["dataset", "kind", *KEYS[1:], "event", "numerator", "evaluable", "rate", "wilson_lower_95",
                     "wilson_upper_95", "valid_only", "positive_seeds", "excluded", "triggered_by_seed",
                     "structural_reason", "independent_seed_trials", "single_value"])
    for r in reports:
        rows = [(["system", None, None, n, None], r["systems"][n]) for n in SYSTEMS]
        rows.extend((["contrast", *(row[k] for k in KEYS[1:])], row) for row in r["comparisons"])
        for base, row in rows:
            for key, e in row["events"].items():
                writer.writerow([r["dataset"], *base, key, e["numerator"], e["evaluable"], e["rate"],
                                 *(e["wilson95"] or [None, None]), e["valid_only"], ",".join(map(str, e["positive_seeds"])),
                                 json.dumps(e["excluded"]), json.dumps(e.get("triggered_by_seed", {})),
                                 e["structural_reason"], e["independent_seed_trials"], e["single_value"]])
    return out.getvalue()


def _differences(reports):
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow([*KEYS, "prediction_seed", *METRICS, JOINT, LOSS, "excluded"])
    for r in reports:
        for row in r["comparisons"]:
            for s in SEEDS:
                missing = {k: e["excluded"][str(s)] for k, e in row["events"].items() if str(s) in e["excluded"]}
                writer.writerow([r["dataset"], *(row[k] for k in KEYS[1:]), s,
                                 *(row["differences"][k][str(s)] for k in METRICS),
                                 *(_indicator(row["events"][k], s) for k in (JOINT, LOSS)),
                                 json.dumps(missing) if missing else None])
    return out.getvalue()


def publish(reports, folder):
    if set(reports) != set(DATASETS):
        raise ValueError("Expected all four P datasets")
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    ordered = {}
    for ds in DATASETS:
        report, filename = reports[ds]
        if report != _load(folder, ds, filename, reg):
            raise ValueError(f"Experiment P evidence changed for {ds}")
        ordered[ds] = report
    index = folder / "experiment-p.md"
    files = {index: _overview(ordered), folder / PRIMARY_TSV: _tsv(ordered.values(), primary=True),
             folder / EVENT_TSV: _events(ordered.values()), folder / DIFF_TSV: _differences(ordered.values())}
    for ds, r in ordered.items():
        files[folder / f"{ds}-p-endpoints.tsv"] = _tsv([r])
        files[folder / f"{ds}-p.md"] = _dataset(r, reports[ds][1])
    for path, content in files.items():
        atomic_write(path, content.encode())
    return index


DESIGN = (
    "Experiment P holds the split (s0, seed 2000), training seed (1000), fitted states and test rows fixed. "
    "Only the prediction seed changes, from 3000 through 3029. The first seed is also the shared observation "
    "in Experiments A and B. Each dataset has 14 requested fits and six fixed comparators. No validation guard is used."
)
METHODS = (
    "B and RW denote baseline and reweighted training. LR is logistic regression, RF a random forest, "
    "NN the neural control and ADB adversarial debiasing. EG denotes Exponentiated Gradient, "
    "CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent."
)
SPREAD = (
    "Balanced accuracy (BA) and the equalized-odds gap (EO gap) are percentages. The gap is the larger "
    "absolute difference in group true-positive or false-positive rates. Higher BA and a smaller gap are "
    "preferable under the study criteria. Sample standard deviations (SDs) are in percentage points. "
    "Ranges show the smallest and largest observed values. Brackets on means show pointwise 95% percentile "
    "intervals from 10,000 draws of prediction seeds with replacement (NumPy PCG64, seed 4000). "
    "They condition on the successful fit and test sample and exclude training and split variation."
)
RELIABILITY = (
    "**Joint improvement** requires a strictly smaller gap and at most two percentage points of BA loss. "
    "**Recall loss** means favorable-class recall fell by more than two points in either group. "
    "A seed can meet both criteria. Each cell shows events / evaluable seeds, the percentage and a pointwise "
    "95% Wilson interval. A dash means no evaluable trial. A dagger (†) marks partial coverage. "
    "Fixed outcomes show the single guaranteed value and the number of checks, without a Wilson interval."
)
BOUNDS = (
    "The frozen rules compare a uniform draw with the score (EG and TO) or the mixing rate (CEO), "
    "including equality. A draw of zero is allowed. Evaluating both ends of the draw range gives lower and "
    "upper labels for each row. These yield conservative bounds on confusion counts, recall, BA and gap. "
    "An event is labelled fixed only when its value follows from those bounds for every draw. "
    "An inconclusive bound leaves seed sensitivity unresolved, even if all 30 decision vectors agree."
)
COMMAND = [
    "## Reproduction", "",
    "Run in the reference environment from the repository root with the saved campaign, A reliability reports "
    "and B results in place. The first command verifies the attempts, replays predictions on both saved "
    "partitions and checks the shared cell before reusing a matching report. Add `--recompute` for fresh bootstrap calculations.", "",
    "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_p",
    r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_p", "```", "",
]


def _spread(row, k):
    d = row["endpoints"][k]["descriptives"]
    span = "–".join(_number(v, False) for v in d["range"]) if d["range"] else "—"
    return [_summary(row, k, signed=False), _number(d["sample_sd"], False), span]


def _event(row, key):
    return _cell(row["events"][key], mark_missing=True)


def _dataset(r, name):
    ds = r["dataset"]
    lines = [
        f"# {DATASET_NAMES[ds]} · Experiment P", "",
        f"[T4 overview](experiment-p.md) · [Spread plot]({CHART}) · [All 80 endpoints]({ds}-p-endpoints.tsv) · "
        f"[Reliability events]({EVENT_TSV}) · [Differences by seed]({DIFF_TSV}) · [Results and receipts]({name})", "",
        DESIGN, "", f"The test set contains {r['test_rows']:,} rows from {r['test_entities']:,} entities. "
        "Each fit uses one-hot encoding and includes the protected attribute.", "", METHODS, "",
        "## How much did each metric change?", "", SPREAD, ""]
    systems, diagnostics = [], []
    for n in SYSTEMS:
        row = r["systems"][n]
        st, a = row["stability"], row["accounting"]
        systems.append([n, f"{a['completed']}/{a['planned']}", *_spread(row, BA), *_spread(row, GAP)])
        changed = st["rows_with_observed_decision_changes"]
        diagnostics.append([n, a["failed_fits"], a["blocked"], f"{a['failed']}/{a['attempted']}" if a["attempted"] else "—",
                            st["distinct_score_vectors"], st["distinct_decision_vectors"],
                            changed if changed is not None else "—", _event(row, "constant_predictions"),
                            _event(row, "near_constant_predictions")])
    lines += _table(["System", "Seeds", "Mean BA", "BA SD", "BA range", "Mean EO gap", "Gap SD", "Gap range"], systems)
    lines += ["## Fits, prediction attempts and decisions", "",
              "One fit supplies all 30 requests for a system. Failures in the prediction column use attempted "
              "predictions as their denominator. Vector counts compare the complete test set across completed seeds. "
              "A changed row received both labels across seeds. A constant prediction gives all rows the same "
              "label within one seed. Near constant means fewer than 2% of rows received the less frequent label "
              "and includes constant predictions.", ""]
    lines += _table(["System", "Failed fits", "Blocked", "Prediction failures", "Score vectors", "Decision vectors",
                     "Changed rows", "Constant", "Near constant"], diagnostics)
    if ds == "german":
        mix = r["inputs"]["CEO(B-RF)"]["3000"]["failed_mix_rates"]["1"]
        lines += [f"CEO(B-RF) failed once. Its group 1 mixing probability was {mix:.8f}, above one. "
                  "All 30 requests were blocked, so there are no prediction trials or intervals for that fit. "
                  "Both comparisons involving this system are unavailable. TO(B-RF) retains all 30 outputs.", ""]
    lines += ["## Fixed comparators", "",
              "Each comparator has one fit and one prediction at seed 3000. The same output is reused for "
              "every comparison against it. Group 1 is the reference group.", ""]
    controls = []
    for n in CORE:
        row = r["fixed_comparators"][n]
        counts = row["accounting"]
        controls.append([n, counts["attempted"], counts["completed"], counts["failed"],
                         *[_number(row["endpoints"][k]["value"], False) if row["endpoints"] else "—" for k in METRICS]])
    lines += _table(["System", "Attempted", "Completed", "Failed", "BA", "EO gap", "Group 0 recall", "Group 1 recall"], controls)
    lines += ["## Reliability across prediction seeds", "", RELIABILITY, "", BOUNDS, ""]
    for contrast, title in (("C4", "EG versus each fixed comparator in its model family"),
                            ("C5", "Postprocessors versus their actual fixed parents"),
                            ("C6", "CEO versus TO on the same parent and prediction seed")):
        pairs = [[x["left"], x["right"], f"{len(x['paired_seeds'])}/30", _event(x, JOINT), _event(x, LOSS)]
                 for x in r["comparisons"] if x["contrast"] == contrast]
        lines += [f"### {contrast} · {title}", "",
                  *_table(["System", "Comparator", "Pairs", "Joint improvement", "Recall loss"], pairs, 2)]
    lines += [
        "## Reading the downloads", "",
        f"The [endpoint table]({ds}-p-endpoints.tsv) gives seed values on their original scale, counts, "
        "quantiles and exclusions. Blank values are unavailable. Sampling an undefined metric invalidates "
        "a bootstrap draw. Only complete draws contribute to a valid-only interval, and log-DI requires "
        "positive group selection rates throughout. EG and TO scores are decision probabilities, so outcome "
        "Brier scores are unavailable for these systems.", "",
        f"The [differences]({DIFF_TSV}) subtract the comparator from the first system. The event indicators "
        "use exact ratios from confusion counts before rounding. "
        f"The [event table]({EVENT_TSV}) includes independent trial counts, exclusions, prediction failure "
        "intervals and the affected groups for recall losses. The JSON retains the decision bounds, "
        "DI cases, run identifiers and input checksums.", "", *COMMAND]
    return "\n".join(lines)


def _overview(reports):
    lines = [
        "# T4 · How much can predictions change with the model held fixed?", "",
        f"[All systems in one figure]({CHART}) · [BA and gap by seed]({PRIMARY_TSV}) · "
        f"[Event counts and intervals]({EVENT_TSV}) · [Paired differences]({DIFF_TSV}) · "
        "[Registered design](../../research/analysis_plan.md#6-procedures-by-experiment)", "",
        "**On Adult Census, threshold optimization after reweighted logistic regression improved balanced "
        "accuracy on all 30 seeds but narrowed the equalized-odds gap on only 15.** Seed 3000, used for "
        "Experiments A and B, was one of those 15. A single set of decisions would miss this variation.", "",
        DESIGN, "", METHODS, "",
        "## Spread across prediction seeds", "", SPREAD, "",
        "The table shows the system with the largest observed gap SD in each dataset. These are descriptive "
        "extremes among the tested fits. The intervals have no adjustment for selecting these examples.", ""]
    peaks, coverage, varying = [], [], []
    for ds, r in reports.items():
        label = f"[{DATASET_NAMES[ds]}]({ds}-p.md)"
        systems = r["systems"]
        done = [n for n in SYSTEMS if systems[n]["completed_seeds"]]
        n = max(done, key=lambda name: systems[name]["endpoints"][GAP]["descriptives"]["sample_sd"])
        peaks.append([label, n, *_spread(systems[n], BA), *_spread(systems[n], GAP)])
        counts = [x["accounting"] for x in systems.values()]
        pairs = sum(len(row["paired_seeds"]) for row in r["comparisons"])
        coverage.append([label, f"{len(done)}/14", f"{sum(a['completed'] for a in counts)}/420",
                         sum(a["blocked"] for a in counts), f"{pairs}/660", f"[TSV]({ds}-p-endpoints.tsv)"])
        eligible = [row for row in r["comparisons"] if row["paired_seeds"]]
        changed = [sum(0 < row["events"][k]["numerator"] < row["events"][k]["evaluable"] for row in eligible)
                   for k in (JOINT, LOSS)]
        varying.append([label, len(eligible), *changed])
    varying.append(["**Total**", *(sum(row[i] for row in varying) for i in (1, 2, 3))])
    lines += _table(["Dataset", "System", "Mean BA", "BA SD", "BA range", "Mean EO gap", "Gap SD", "Gap range"], peaks, 2)
    lines += [
        "On German Credit, TO(ADB) had one vector of decision probabilities. Its 30 seeds produced 27 different "
        "decision vectors, and 23 of 200 test rows changed labels at least once. The largest BA SD in "
        "Experiment P was 1.53 points for German CEO(RW-LR).", "",
        "## How often did the conclusion change?", "", RELIABILITY, "",
        "The last two columns count comparisons in which the event occurred on some seeds and was absent "
        "on others. Systems share observations, parents and seeds. The comparisons are dependent.", "",
        *_table(["Dataset", "Evaluable comparisons", "Joint outcome varied", "Recall outcome varied"], varying),
        "Two examples show why both criteria matter. On Adult Census, TO(RW-LR) raised BA by 1.13 to 1.63 "
        "points relative to its parent, while the gap difference ranged from −1.24 to +3.80 points. On Taiwan "
        "Credit, TO(RW-RF) met the joint criterion on every seed. On 23 of those same seeds, group 0 recall "
        "fell by more than two points.", ""]
    examples = []
    for ds, tag in (("adult", "to-rw-lr"), ("taiwan", "to-rw-rf")):
        row, = [r for r in reports[ds]["comparisons"] if r["tag"] == tag]
        examples.append([DATASET_NAMES[ds], row["left"], row["right"], _event(row, JOINT), _event(row, LOSS)])
    lines += _table(["Dataset", "System", "Fixed parent", "Joint improvement", "Recall loss"], examples, 3)
    lines += [
        "## Identical outputs and fixed events", "",
        "Four fits produced identical decisions across all 30 seeds. These were EG-RF on German Credit, "
        "Taiwan Credit and Adult Census, and EG-LR on Taiwan Credit. They have zero observed spread. "
        "Within each of the 1,650 completed runs, each label appeared on at least 2% of test rows.", "", BOUNDS, "",
        "For 23 comparisons the bounds rule out recall loss. For example, on German Credit the frozen CEO "
        "rule for RW-LR can only preserve or raise the recall of each group relative to that parent. "
        "The dataset tables identify all such cases.", "",
        "## Coverage and downloads", "",
        "Each dataset page gives all 14 systems and 22 comparisons. EG uses its fixed baseline and reweighted "
        "comparators. CEO and TO each use their actual fixed parent and are paired with one another by "
        "prediction seed on that parent. Each of the six comparators per dataset contributes just one saved "
        "prediction. The counts below exclude those comparator runs.", "",
        *_table(["Full results", "Successful fits", "Completed requests", "Blocked", "Paired seeds", "80 endpoints"], coverage),
        "German CEO(B-RF) failed once because its fitted mixing probability exceeded one. This blocked 30 "
        "predictions and left two comparisons unavailable. All attempted predictions succeeded. No event "
        "rate or interval is reported for an empty denominator.", "",
        "The supplements distinguish blocked predictions from undefined metrics. On German Credit, group 1 "
        "adverse-class precision was defined for 18 CEO(ADB) seeds and 16 CEO(RW-RF) seeds. Neither had a "
        "fully defined bootstrap draw. EG and TO emit decision probabilities, so outcome Brier scores are "
        "unavailable for these systems.", "", *COMMAND]
    return "\n".join(lines)
