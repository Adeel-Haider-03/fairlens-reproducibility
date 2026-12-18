"""Publish the T5 comparisons, matched blocks and event denominators from checksummed evidence."""
import csv
from hashlib import sha256
from io import StringIO
import json
from statistics import mean

from scripts import experiment_t5 as t5
from scripts.b_tables import _number
from scripts.d_tables import _table
from scripts.experiment_t5 import BA, GAP, BLOCKS, DATASETS, EVENTS, PAIRS, RECALL, VIEWS, _content, _linked
from scripts.reproduce import DATASET_NAMES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


MAIN = "experiment-t5.tsv"
TRIALS = "experiment-t5-blocks.tsv"
FREQ = "experiment-t5-events.tsv"
LABELS = {"C4": "Exponentiated Gradient within family", "C5": "Postprocessors versus their own parents",
          "C6": "Calibrated equalized odds versus threshold optimization"}
PREFIX = ["dataset", "contrast", "tag", "left", "right", "experiment"]
COUNTS = ["planned", "attempted_fits", "failed_fits", "blocked_fits", "attempted", "completed", "failed", "blocked"]
HITS = {"A": "positive_seeds", "B": "positive_splits"}
GROUPS = {"A": "triggered_by_seed", "B": "groups_by_split"}


def _validate(r, ds, reg):
    if (r["dataset"] != ds or r["table"] != "T5" or r["figure"] != "F4"
            or r["analysis_snapshot"] != reg["snapshot"] or r["manifest_id"] != reg["manifest_id"]
            or r["prediction_seed"] != 3000 or r["experiments"] != {
                "A": {"training_seeds": list(BLOCKS["A"]), "split_seed": 2000},
                "B": {"split_seeds": list(BLOCKS["B"]), "training_seed": 1000}}
            or len(r["comparisons"]) != 22):
        raise ValueError("Unexpected T5 study design")
    seen = {}
    for row, (key, names) in zip(r["comparisons"], PAIRS.items(), strict=True):
        if (row["contrast"], row["tag"], row["left"], row["right"]) != (*key, *names):
            raise ValueError("Unexpected T5 arm order")
        seen[key] = row
        t5._shared(row["A"], row["B"])
        for exp, ids in BLOCKS.items():
            item = row[exp]
            paired = item["paired"]
            if (paired != [s for s in ids if str(s) not in item["excluded"]]
                    or item["valid_only"] != (len(paired) < len(ids))
                    or item["verified_fixed"] != (exp == "A" and all(n.rstrip(")").endswith("-LR") for n in names))):
                raise ValueError("Wrong denominator or fixed classification")
            for k in (BA, GAP):
                e = item["endpoints"][k]
                vals = e["block_values"]
                if (set(vals) != set(map(str, ids)) or [s for s in ids if vals[str(s)] is not None] != paired
                        or not t5._close(e["estimate"], mean(vals[str(s)] for s in paired))
                        or not t5._close(e["estimate"], e["left_mean"]-e["right_mean"])):
                    raise ValueError("T5 paired values disagree")
                for view in VIEWS[exp]:
                    result = e[view]
                    if (not t5._close(e["estimate"], result["estimate"]) or result["valid_replicates"] != 10000
                            or result["undefined_replicates"] or result["interval"] != result["valid_only_interval"]
                            or not result["interval"] or not -1 <= result["interval"][0] <= result["interval"][1] <= 1):
                        raise ValueError("T5 requires complete registered intervals")
            for ev in item["events"].values():
                hits = ev[HITS[exp]]
                if (not set(hits) <= set(paired) or ev["evaluable"] != len(paired)
                        or set(ev["excluded"]) != set(item["excluded"]) or len(hits) != ev["numerator"]):
                    raise ValueError("Wrong T5 event denominator")
            if key[0] == "C6":
                x, y = [seen["C5", child+"-"+key[1]][exp] for child in ("ceo", "to")]
                if item["common_parent"] != t5._common_parent(x, y, item):
                    raise ValueError("Wrong T5 common-parent effects")


def verified_reports(folder):
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    for ds in DATASETS:
        r, _ = _linked(folder, f"{ds}-t5")
        _validate(r, ds, reg)
        yield ds, r


def _writer(headers):
    stream = StringIO()
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    return stream, writer


def _views(item, e, v):
    if v not in e or (v == "fixed_test" and item["verified_fixed"]):
        return [None] * 3
    return [*e[v]["interval"], e[v]["valid_replicates"]]


def _exports(reports):
    primary, w = _writer([*PREFIX, "endpoint", "paired", "valid_only", "verified_fixed",
        "left_mean_matched", "right_mean_matched", "estimate",
        *(v+"_"+col for v in ("fixed_test", "combined", "split") for col in ("lower_95", "upper_95", "valid_draws")),
        "ceo_minus_parent_common", "to_minus_parent_common",
        *(side+"_"+k for side in ("left", "right") for k in COUNTS), "excluded_blocks", "evidence_file", "sha256"])
    events, we = _writer([*PREFIX, "paired", "valid_only", "verified_fixed", *RECALL,
        *(kind+"_"+f for kind in EVENTS for f in
          ("hits", "evaluable", "single_value", "wilson_lower_95", "wilson_upper_95")),
        "joint_and_recall_loss", "excluded_blocks"])
    trials, wt = _writer([*PREFIX, "training_seed", "split_seed", "shared_s0_m0", "matched", BA, GAP, *EVENTS,
                         "group_0_recall_loss", "group_1_recall_loss", "unavailable"])
    for ds, report in reports.items():
        for row in report["comparisons"]:
            for exp, ids in BLOCKS.items():
                item = row[exp]
                prefix = [ds, *(row[k] for k in PREFIX[1:-1]), exp]
                base = [len(item["paired"]), item["valid_only"], item["verified_fixed"]]
                excluded = ",".join(sorted(item["excluded"]))
                source = item["source"] if exp == "A" else report["sources"]["B"]
                for k in (BA, GAP):
                    e = item["endpoints"][k]
                    common = item.get("common_parent", {}).get(k, {})
                    w.writerow([*prefix, k, *base, e["left_mean"], e["right_mean"], e["estimate"],
                        *(_v for v in ("fixed_test", "combined", "split") for _v in _views(item, e, v)),
                        common.get("ceo_minus_parent"), common.get("to_minus_parent"),
                        *(item["arms"][row[side]][field] for side in ("left", "right") for field in COUNTS),
                        excluded, source["file"], source["sha256"]])
                event_rows = [item["events"][kind] for kind in EVENTS]
                hits = [set(e[HITS[exp]]) for e in event_rows]
                groups = event_rows[1][GROUPS[exp]]
                we.writerow([*prefix, *base, *(item["recall"][k] for k in RECALL),
                    *(v for ev in event_rows for v in [ev["numerator"], ev["evaluable"], ev.get("single_value"),
                                                      *(ev.get("wilson95") or (None, None))]),
                    len(hits[0] & hits[1]), excluded])
                for s in ids:
                    ok = s in item["paired"]
                    wt.writerow([*prefix, s if exp == "A" else 1000, s if exp == "B" else 2000, s == ids[0], ok,
                        *(item["endpoints"][k]["block_values"][str(s)] for k in (BA, GAP)),
                        *(s in found if ok else None for found in hits),
                        *(g in groups.get(str(s), []) if ok else None for g in t5.events.RECALL),
                        json.dumps(item["excluded"][str(s)], sort_keys=True) if not ok else None])
    return {MAIN: primary.getvalue(), TRIALS: trials.getvalue(), FREQ: events.getvalue()}


DESIGN = (
    "A varies 30 training seeds on split s0. The fixed-test interval resamples seed pairs. "
    "The combined interval also resamples the same test observations for all runs in a draw, within group "
    "and outcome, keeping Adult duplicate blocks together. B varies ten splits at training seed 1000. "
    "Its interval resamples paired splits conditional on the dataset and partition procedure. The test "
    "sets overlap. Both designs use prediction seed 3000 and share s0 at training seed 1000. "
    "Each interval is pointwise 95% from 10,000 percentile bootstrap draws (PCG64, seed 4000)."
)
DIRECTION = (
    "All differences are first minus second in percentage points. Higher balanced accuracy (BA) "
    "and a lower equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute "
    "group difference in true-positive or false-positive rates."
)
METHODS = (
    "B and RW inside a model name mean baseline and reweighted training. LR is logistic regression, "
    "RF random forest, NN the neural control and ADB adversarial debiasing. EG is Exponentiated Gradient. "
    "CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent."
)
EVENT_TEXT = (
    "Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. "
    "Recall loss means either group’s recall fell by more than two points. Both events can occur together. "
    "The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. "
    "B frequencies describe overlapping splits."
)
COMMANDS = [
    "## Reproduction", "",
    "Run in the reference environment with the linked A comparisons, A reliability, F1 and B reports. "
    "The first command verifies the stored evidence, replays fixed-test and split draws and checks the A "
    "combined intervals against the original reports. The second redraws F4. No fitting is required.", "",
    "~~~powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t5",
    r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f4", "~~~", "",
]


def _get(reports, ds, tag):
    row, = [x for x in reports[ds]["comparisons"] if x["tag"] == tag]
    return row


def _interval(e, view):
    lo, hi = e[view]["interval"]
    return f"[{_number(lo)}, {_number(hi)}]"


def _status(item, exp):
    return f"{len(item['paired'])}/{len(BLOCKS[exp])}" + (" †" if item["valid_only"] else "")


def _result(item, key, view):
    e = item["endpoints"][key]
    return f"{_number(e['estimate'])} {_interval(e, view)}"


def _recall_display(value):
    # German C6 RW-RF group 0 in B is zero by exact confusion ratios.
    # Keep the evaluator result in JSON/TSV, including subtraction noise.
    return _number(0. if abs(value) < 1e-14 else value)


def _label(row):
    return f"{row['left']} − {row['right']}"


def _freq(e, exp):
    if exp == "A" and e["structural_reason"]:
        return "Yes · fixed" if e["single_value"] else "No · fixed"
    text = f"{e['numerator']}/{e['evaluable']}"
    if exp == "A":
        lo, hi = e["wilson95"]
        text += f" [{lo:.1%}, {hi:.1%}]"
    return text


def _german(rows):
    lines = ["## German Credit exclusions and common parents", "",
             "CEO fits failed for some blocks. Each such failure removes one CEO versus parent pair and one "
             "CEO versus TO pair. TO versus parent still uses its own complete set. A lists training seeds. "
             "B lists split indices s0–s9. The shared failure of CEO(B-RF) at s0 and training seed 1000 counts once.", ""]
    status, common = [], []
    for row in rows:
        if row["contrast"] != "C6":
            continue
        for exp in BLOCKS:
            item = row[exp]
            if not item["excluded"]:
                continue
            missing = ", ".join(s if exp == "A" else f"s{int(s)-2000}" for s in sorted(item["excluded"]))
            parent = row["left"][4:-1]
            status.append([parent, exp, _status(item, exp), missing])
            for k, label in ((BA, "BA"), (GAP, "EO gap")):
                details = item["common_parent"][k]
                common.append([parent, exp, label, len(item["paired"]), _number(details["ceo_minus_parent"]),
                               _number(details["to_minus_parent"]), _number(item["endpoints"][k]["estimate"])])
    lines += _table(["Parent", "Design", "Pairs", "Excluded blocks"], status, 2)
    lines += ["Each entry below uses the same successful blocks in all three columns. Subtracting the two "
              "changes from the parent gives the direct C6 estimate before rounding. On the baseline forest, "
              "B retains s1, s3 and s9. Combining all ten TO splits with only three CEO splits would change the "
              "question.", ""]
    lines += _table(["Parent", "Design", "Metric", "Pairs", "CEO − parent", "TO − parent", "CEO − TO"], common, 3)
    return lines


def _dataset(r, filename):
    ds = r["dataset"]
    rows = r["comparisons"]
    lines = [f"# {DATASET_NAMES[ds]} · Table T5 and Figure F4", "",
             f"[Overview](experiment-t5.md) · [Figure F4](../figures/{ds}-f4.png) · [Evidence]({filename}) · "
             f"[All A results]({ds}-a-f1.md) · [A events]({ds}-a-reliability.md) · [All B results]({ds}-b.md)", "",
             DIRECTION, "", DESIGN, "", METHODS, "",
             "A dagger (†) marks a valid-only estimate conditional on successful pairs. Fixed indicates one "
             "conditional value for two verified training-seed-invariant logistic paths on the fixed test. "
             "A combined intervals still include variation from resampling the test rows.", "",
             f"![{DATASET_NAMES[ds]} paired means and intervals by training seed and split](../figures/{ds}-f4.png)", ""]
    if ds == "german":
        lines.extend(_german(rows))
    if ds == "compas":
        lines += ["These results describe the historical COMPAS cohort. [Screening-date cutoff sensitivity](compas-d21.md)", ""]
    for c, title in LABELS.items():
        lines += [f"## {c} · {title}", "",
                  "Each comparison links to its original A report. The A and B rows have separate matched denominators.", ""]
        part = [row for row in rows if row["contrast"] == c]
        values, counts = [], []
        for row in part:
            link = f"[{_label(row)}]({t5.f1.stem(ds, c, row['tag'])}.md)"
            for exp in BLOCKS:
                item = row[exp]
                fields = []
                for k in (BA, GAP):
                    e = item["endpoints"][k]
                    fixed = ("Fixed" if item["verified_fixed"] else _interval(e, "fixed_test")) if exp == "A" else "—"
                    fields.extend([_number(e["estimate"]), fixed, _interval(e, "combined" if exp == "A" else "split")])
                values.append([link, exp, _status(item, exp), *fields])
                counts.append([_label(row), exp, *(_recall_display(item["recall"][k]) for k in RECALL),
                               *(_freq(item["events"][k], exp) for k in EVENTS)])
        lines += _table(["Comparison", "Design", "Pairs", "BA", "A fixed test", "A combined or B splits",
                         "EO gap", "A fixed test", "A combined or B splits"], values, 2)
        lines += ["### Group recall and events", "", EVENT_TEXT, "",
                  "Recall columns give mean differences on the matched blocks. Event columns give counts and, "
                  "where applicable, intervals for the event rate.", ""]
        lines += _table(["Comparison", "Design", "Group 0 recall", "Group 1 recall", "Joint", "Recall loss"], counts, 2)
    return "\n".join(lines + COMMANDS)


def _coverage(reports):
    data = []
    for ds, r in reports.items():
        values = []
        for exp in BLOCKS:
            totals = r["lineage"][exp]["matched_pairs"]
            values += [f"{totals[c]:,}/{len(BLOCKS[exp])*n:,}" for c, n in (("C4",4), ("C5",12), ("C6",6))]
        data.append([f"[{DATASET_NAMES[ds]}]({ds}-t5.md)", f"[F4](../figures/{ds}-f4.png)", *values])
    return _table(["Table T5", "Figure", "A C4", "A C5", "A C6", "B C4", "B C5", "B C6"], data, 2)


def _tally(reports):
    data = []
    for label, match in (("EG − family comparator", "eg-"), ("CEO − parent", "ceo-"),
                         ("TO − parent", "to-"), ("CEO − TO", None)):
        rows = [row for r in reports.values() for row in r["comparisons"] if
                (row["tag"].startswith(match) if match else row["contrast"] == "C6")]
        for exp in BLOCKS:
            view = "combined" if exp == "A" else "split"
            fields = []
            for k in (BA, GAP):
                ep = [row[exp]["endpoints"][k] for row in rows]
                bounds = [e[view]["interval"] for e in ep]
                fields += [sum(e["estimate"] < 0 for e in ep), sum(e["estimate"] == 0 for e in ep),
                           sum(e["estimate"] > 0 for e in ep), sum(lo > 0 or hi < 0 for lo, hi in bounds)]
            data.append([label, exp, len(rows), *fields])
    return _table(["Comparison", "Design", "Total", "BA −", "BA 0", "BA +", "BA excludes 0",
                   "Gap −", "Gap 0", "Gap +", "Gap excludes 0"], data, 2)


def _overview(reports):
    paired = [(ds, row) for ds, r in reports.items() for row in r["comparisons"]]
    for exp in BLOCKS:
        exceptions = [(ds, row["tag"]) for ds, row in paired if row["contrast"] == "C6"
                      and row[exp]["endpoints"][GAP]["estimate"] <= 0]
        if exceptions != [("german", "rw-lr")]:
            raise ValueError("Recheck the direct postprocessor interpretation")
    direct = _get(reports, "german", "b-rf")["B"]
    unmatched = (_get(reports, "german", "ceo-b-rf")["B"]["endpoints"][GAP]["estimate"]
                 - _get(reports, "german", "to-b-rf")["B"]["endpoints"][GAP]["estimate"])
    cases = []
    for ds, tag in (("compas", "eg-rf-b"), ("compas", "eg-rf-rw"), ("compas", "ceo-adb"),
                    ("german", "to-adb"), ("german", "rw-lr"), ("german", "b-rf")):
        row = _get(reports, ds, tag)
        for exp in BLOCKS:
            item = row[exp]
            view = "combined" if exp == "A" else "split"
            cases.append([DATASET_NAMES[ds], _label(row), exp, _status(item, exp),
                          _result(item, BA, view), _result(item, GAP, view)])
    lines = [
        "# T5 and F4 · Which comparisons hold across training seeds and data splits?", "",
        f"[Matched means and intervals]({MAIN}) · [All paired blocks]({TRIALS}) · [Group recall and events]({FREQ}) "
        "· [Study design](../../research/analysis_plan.md#5-comparison-family)", "",
        "**Threshold optimization had the smaller mean equalized-odds gap in 23 of 24 comparisons with "
        "calibrated equalized odds in each experiment.** Both methods used the same fitted parent. "
        "The exception in both designs was reweighted logistic regression on German Credit. Its A combined "
        "and B split intervals both included zero. The gap intervals favored threshold optimization in "
        "16 of 24 A combined comparisons and 22 of 24 B split comparisons. Balanced accuracy favored threshold optimization in 16 "
        "of 24 comparisons across training seeds and 15 of 24 across splits.", "",
        DIRECTION, "", DESIGN, "",
        "## Tables and figures", "",
        "Each dataset has 22 comparisons. The counts below are available pairs out of planned pairs. "
        "C4 compares Exponentiated Gradient with baseline and reweighted models within the same family. "
        "C5 compares each postprocessor with its own fitted parent. C6 compares the two postprocessors directly.", "",
        *_coverage(reports),
        "A has 2,576 of 2,640 planned pairs and B has 826 of 880. All losses follow German Credit CEO fit "
        "failures. There were 32 failures in A and 27 in B, including one shared failure. Counting that fit "
        "once gives 58 distinct failures and 58 blocked predictions across 3,120 distinct fit attempts. "
        "Each failed CEO fit affects two comparisons. A dagger (†) marks valid-only results.", "",
        "## What changed with the comparator?", "", METHODS, "",
        "Against their own parents, CEO reduced mean balanced accuracy in all 24 comparisons in each design. "
        "TO narrowed the mean gap in 20 of 24 comparisons in each design, with mean balanced accuracy "
        "lower in 18 of 24 comparisons in A and 19 of 24 in B.", "",
        "On COMPAS, EG with a random forest narrowed the mean gap relative to the baseline forest but "
        "widened it relative to the reweighted forest in both designs. The A combined intervals included "
        "zero in both comparisons. In B, only the comparison with the baseline excluded zero for the gap.", "",
        "For CEO after adversarial debiasing on COMPAS, even the direction depended on the design. The gap "
        "widened across training seeds on s0 and narrowed across splits at training seed 1000. The designs "
        "change which factor varies, so this difference cannot isolate a cause. COMPAS uses the historical "
        "cohort. See the [screening-date sensitivity](compas-d21.md) for the evaluation-only restriction.", "",
        "On German Credit, TO after adversarial debiasing narrowed the gap while losing at most two points "
        "of BA or gaining accuracy on every split. Yet group 1 recall fell by more than two points on nine "
        "of the ten splits, with a mean change of "
        "−7.63 points over all ten. The accuracy margin applies to overall BA. It places no lower bound "
        "on either group’s recall.", "",
        "The examples below show A combined and B split intervals. The dataset tables also show A fixed-test "
        "intervals and matched recall differences for both groups.", "",
        *_table(["Dataset", "Comparison", "Design", "Pairs", "BA, 95%", "EO gap, 95%"], cases, 3),
        "## Why C6 uses the common successful pairs", "",
        "For the German Credit baseline forest, CEO produced predictions on three splits and TO on ten. "
        "Restricting both to s1, s3 and s9 gives a mean gap difference of "
        f"**{_number(direct['endpoints'][GAP]['estimate'])} points** for CEO minus TO. Subtracting the two "
        f"C5 averages with different denominators would give {_number(unmatched)} points. Only the common "
        "three splits compare the same parent fits and test observations. "
        "[Excluded blocks and matched C5 differences](german-t5.md#german-credit-exclusions-and-common-parents)", "",
        "## Direction of mean differences", "",
        "The minus, zero and plus columns count signs of the paired means. The last column for each metric "
        "counts A combined or B split intervals wholly above or below zero. The same data and fitted systems "
        "appear in multiple rows. These are descriptive counts with no simultaneous coverage. An interval "
        "containing zero does not establish equivalence.", "",
        *_tally(reports),
        "The [registered recipes](../../PLAN.md) have different objectives. EG fits new estimators in the "
        "specified family under an equalized-odds constraint. CEO uses a weighted error cost and a 0.5 "
        "decision threshold. TO optimizes validation accuracy under an equalized-odds constraint. The observed "
        "test gaps describe these particular fits and choices. "
        "[Calibration of CEO inputs](experiment-a-calibration.md) · [Prediction-seed sensitivity](experiment-p.md)", "",
        "## Reading the exports", "",
        EVENT_TEXT, "",
        "TSV differences and interval endpoints are on the original scale. Multiply by 100 for percentage "
        "points. The main file has one row per comparison, experiment and metric. The left and right means "
        "use exactly the same pairs. The common-parent columns show C5 changes on the C6 intersection. "
        "Counts ending in attempted, completed, failed or blocked refer to prediction requests. Counts for "
        "fits are separate. A fixed-test interval is blank for a verified invariant path. The combined interval "
        "remains available. Other empty interval columns belong to the other design.", "",
        "The blocks file retains every scheduled position, including missing observations with reasons and "
        "the shared s0/m0 position in each design. Event flags use the original exact confusion ratios. "
        "In the events file a fixed A result has a single yes or no value and no Wilson interval. "
        "German C6 on the reweighted forest has a group 0 recall difference of exactly zero across splits "
        "by the confusion counts. Its table shows 0.00 and its export retains the floating-point residual. "
        "The event counts describe the same scheduled assignments as the differences. The two studies "
        "must be read separately.", "",
        "For the original evidence see [A intervals and distributions](experiment-a-f1.md), "
        "[A reliability](experiment-a-reliability.md) and [B split results](experiment-b.md). "
        "The lineage check compares registry nodes, parent run IDs and validation-score checksums. "
        "A also carries the C4 estimator hashes. B uses its registered training seed and original recipe checks "
        "for EG because its report has no separate EG estimator hash.", "",
        *COMMANDS]
    return "\n".join(lines)


def publish(reports, folder):
    if set(reports) != set(DATASETS):
        raise ValueError("Expected all four T5 datasets")
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    ordered = {}
    for ds in DATASETS:
        r, name = reports[ds]
        data = _content(r)
        if name != f"{ds}-t5-{sha256(data).hexdigest()[:16]}.json" or (folder / name).read_bytes() != data:
            raise ValueError(f"Evidence changed for {ds}")
        _validate(r, ds, reg)
        ordered[ds] = r
    files = _exports(ordered)
    for ds, r in ordered.items():
        files[f"{ds}-t5.md"] = _dataset(r, reports[ds][1])
    files["experiment-t5.md"] = _overview(ordered)
    for name, value in files.items():
        atomic_write(folder / name, value.encode("utf-8"))
    return folder / "experiment-t5.md"
