"""T7. Render the complete neural sensitivity grid and seed-level data from Experiment F."""
import csv
from hashlib import sha256
from io import StringIO
import json
import re

from scripts.b_tables import _number, _summary
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from scripts.d_tables import _table
from scripts.experiment_f import COMPARISONS, DATASETS, GRID, PRIMARY, SEEDS, SYSTEMS
from scripts.reliability_tables import _cell
from scripts.reproduce import DATASET_NAMES, HEADLINES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


BA, GAP = HEADLINES
CONTRASTS = {"adb-nn": "Adversarial debiasing versus the neural control at the same epoch count",
             "adb-primary": "Alternative adversarial settings versus the primary setting",
             "ceo-adb": "Calibrated equalized odds versus its own adversarial parent",
             "to-adb": "Threshold optimization versus its own adversarial parent",
             "ceo-to": "Calibrated equalized odds versus threshold optimization on the same parent"}
PRIMARY_TSV = "experiment-f-primary.tsv"
EVENT_TSV = "experiment-f-events.tsv"
CHART = "../figures/experiment-f-sensitivity.png"
BASE = ["dataset", "kind", "contrast", "epochs", "weight", "left", "right"]


def _load(folder, ds, name, reg):
    data = (folder / name).read_bytes()
    if name != f"{ds}-f-{sha256(data).hexdigest()[:16]}.json":
        raise ValueError(f"F evidence checksum differs for {ds}")
    r = json.loads(data)
    if (r["dataset"] != ds or r["experiment"] != "F" or r["primary"] != PRIMARY
            or r["analysis_snapshot"] != reg["snapshot"] or r["manifest_id"] != reg["manifest_id"]
            or r["view"] != "fixed_test" or r["training_seeds"] != list(SEEDS)
            or (r["split_seed"], r["prediction_seed"]) != (2000, 3000) or not r["include_protected"]
            or r["encoding"] != "onehot" or r["systems"].keys() != SYSTEMS.keys()
            or r["inputs"].keys() != SYSTEMS.keys() or len(r["comparisons"]) != len(COMPARISONS)):
        raise ValueError(f"Incompatible F design for {ds}")
    for name, spec in SYSTEMS.items():
        if (any(r["systems"][name][k] != v for k, v in spec.items())
                or set(r["inputs"][name]) != set(map(str, SEEDS))):
            raise ValueError(f"Unexpected F system or seed inventory for {name}")
    for row, expected in zip(r["comparisons"], COMPARISONS):
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError(f"Incompatible F comparison for {ds}")
    return r


def verified_reports(folder):
    """Follow the linked digest for each dataset, leaving historical versions in place."""
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    for ds in DATASETS:
        text = (folder / f"{ds}-f.md").read_text("utf-8")
        names = set(re.findall(r"\]\((" + ds + r"-f-[a-f0-9]{16}\.json)\)", text))
        if len(names) != 1:
            raise ValueError(f"Expected a single linked F evidence file for {ds}")
        yield ds, _load(folder, ds, names.pop(), reg)


def _rows(reports):
    for r in reports:
        for name in SYSTEMS:
            row = r["systems"][name]
            yield [r["dataset"], "system", None, row["epochs"], row["weight"], name, None], row
        for row in r["comparisons"]:
            yield [r["dataset"], "contrast", row["contrast"], row["epochs"], row["weight"],
                   row["left"], row["right"]], row


def _tsv(reports, *, primary=False):
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow([*BASE, "endpoint", "planned", "completed", "metric_valid", "completed_metric_undefined",
                     "valid_only", "estimate", "lower_95", "upper_95", "valid_only_lower_95", "valid_only_upper_95",
                     "valid_replicates", "undefined_replicates", "mean_on_valid", "sample_sd", "median",
                     "quantile_0.025", "quantile_0.975", "min", "max", *SEEDS, "unavailable_seeds",
                     "undefined_reasons", "no_interval_reason", "left_mean_matched", "right_mean_matched"])
    for base, row in _rows(reports):
        if row["endpoints"].keys() != set(ALL_ENDPOINTS):
            raise ValueError("Incomplete F endpoint inventory")
        for key in HEADLINES if primary else ALL_ENDPOINTS:
            entry = row["endpoints"][key]
            d = entry["descriptives"]
            conditional = entry["valid_only_interval"] if entry["interval"] is None else None
            writer.writerow([*base, key, len(SEEDS), d["completed"], d["metric_valid"], d["completed_metric_undefined"],
                             entry["valid_only"], entry["estimate"], *(entry["interval"] or [None, None]),
                             *(conditional or [None, None]), entry["valid_replicates"], entry["undefined_replicates"],
                             d["mean"], d["sample_sd"], d["median"], d["quantile_0.025"], d["quantile_0.975"],
                             *(d["range"] or [None, None]), *(entry["block_values"][str(s)] for s in SEEDS),
                             ",".join(sorted(row["excluded"])), json.dumps(entry["undefined_reasons"], sort_keys=True),
                             entry.get("no_interval_reason"), entry.get("left_mean_matched"), entry.get("right_mean_matched")])
    return out.getvalue()


def publish(reports, folder):
    if set(reports) != set(DATASETS):
        raise ValueError("Expected the full F grid for four datasets")
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    ordered = {}
    for ds in DATASETS:
        report, filename = reports[ds]
        if report != _load(folder, ds, filename, reg):
            raise ValueError(f"Experiment F evidence changed for {ds}")
        ordered[ds] = report
    for ds, report in ordered.items():
        atomic_write(folder / f"{ds}-f-endpoints.tsv", _tsv([report]).encode())
    atomic_write(folder / PRIMARY_TSV, _tsv(ordered.values(), primary=True).encode())
    atomic_write(folder / EVENT_TSV, _events(ordered.values()).encode())
    for ds, report in ordered.items():
        atomic_write(folder / f"{ds}-f.md", _dataset(report, reports[ds][1]).encode())
    index = folder / "experiment-f.md"
    atomic_write(index, _overview(ordered).encode())
    return index


DESIGN = (
    "Adversarial debiasing (ADB) uses four adversary loss weights and two training durations. Each model has "
    "ten training seeds (1000–1009) on split s0, with prediction seed 3000, one-hot encoding and the protected "
    "attribute included. The neural control (NN) has the same epoch count with debiasing disabled. "
    "**The primary setting remains 50 epochs at weight 0.1.** The other seven settings measure sensitivity."
)
UNCERTAINTY = (
    "Differences are percentage points, first system minus second. Higher balanced accuracy (BA) and a "
    "smaller equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group "
    "difference in true-positive or false-positive rates. Brackets on means show pointwise 95% percentile "
    "intervals from 10,000 draws over training seeds (PCG64, seed 4000). Comparisons resample matched "
    "seeds together. These intervals condition on the same held-out rows and prediction seed. They do "
    "not cover variation across splits or provide simultaneous coverage across the grid."
)
RELIABILITY = (
    "Joint improvement means a narrower gap with no more than two points of BA loss. Recall loss means "
    "favorable-class recall fell by more than two points in either group. A seed can meet both criteria. "
    "Event counts use evaluable seeds. Percentages in brackets give pointwise 95% Wilson intervals. "
    "A dagger (†) marks partial coverage. A dash means no evaluable value."
)
COMMAND = [
    "## Reproduction", "",
    "Run from the repository root in the reference environment on laptop A with campaign outputs, "
    "Experiment A reliability reports and Experiment C matrices available. The first command verifies "
    "all inputs before using matching estimates. Add `--recompute` to recalculate the intervals.", "",
    "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_f",
    r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f", "```", "",
]


def _weights(row):
    return [row["epochs"], row["weight"] if row["weight"] is not None else "—"]


def _event(row, k, intervals=True):
    return _cell(row["events"][k], intervals=intervals, mark_missing=True)


def _pair(row, intervals):
    return [*_weights(row), f"{len(row['paired_seeds'])}/10", _summary(row, BA), _summary(row, GAP),
            _event(row, "joint_improvement", intervals), _event(row, "recall_deterioration", intervals)]


def _failures(report):
    failed = []
    for name in SYSTEMS:
        row = report["systems"][name]
        a = row["accounting"]
        if row["excluded"]:
            failed.append([name, _event(row, "fit_failure"), a["blocked"], a["completed"],
                           ", ".join(sorted(row["excluded"]))])
    if not failed:
        return ["All 260 fits and predictions completed.", ""]
    return ["A strict CEO fit fails if a mixing probability is outside [0, 1]. Every failed fit here had a "
            "probability above one and blocked one prediction. The same failure affects CEO versus ADB and "
            "CEO versus TO. Each fit counts once. The evidence retains mixing rates and failure identities.", "",
            *_table(["System", "Failed fits", "Blocked predictions", "Completed", "Missing training seeds"], failed)]


def _dataset(report, filename):
    ds = report["dataset"]
    lines = [
        f"# {DATASET_NAMES[ds]} · Experiment F", "",
        f"[T7 overview](experiment-f.md) · [Sensitivity plot]({CHART}) · [All 80 endpoints]({ds}-f-endpoints.tsv) · "
        f"[Event counts and exclusions]({EVENT_TSV}) · [Full results and receipts]({filename})", "",
        DESIGN, "", f"All settings use the same {report['test_rows']:,} test rows from "
        f"{report['test_entities']:,} entities. The 50-epoch NN control, primary ADB and its two postprocessors "
        "share their ten assignments with Experiments A and C. These observations count once.", "",
        UNCERTAINTY, "", RELIABILITY, "",
        "Calibrated equalized odds (CEO) and threshold optimization (TO) use the same fitted ADB parent "
        "within a seed and setting. The tests use the validation-fitted postprocessors directly. "
        "Epoch and weight columns identify the ADB setting, including when it supplies a postprocessor's scores.", "",
        "## Fit failures and blocked predictions", "", *_failures(report)]
    for contrast, label in CONTRASTS.items():
        lines += ["## " + label, ""]
        if contrast == "adb-primary":
            lines += ["The second system always uses 50 epochs and weight 0.1. Where both factors change, "
                      "the comparison measures their combined change.", ""]
        rows = [_pair(r, True) for r in report["comparisons"] if r["contrast"] == contrast]
        lines += _table(["Epochs", "Weight", "Pairs", "BA", "EO gap", "Joint improvement", "Recall loss"], rows, 0)
    lines += ["## Individual systems", "",
              "The two numbers after ADB denote epochs and adversary loss weight. The number after NN denotes "
              "epochs. Each mean and sample standard deviation (SD) uses that system’s own completed seeds. "
              "BA and EO gap are percentages and SDs are in percentage points. The distinct counts refer to "
              "complete vectors across the fixed test rows.", ""]
    systems, constants = [], []
    for n in SYSTEMS:
        row = report["systems"][n]
        stability = row["stability"]
        cells = []
        for k in HEADLINES:
            cells.extend([_summary(row, k, signed=False), _number(row["endpoints"][k]["descriptives"]["sample_sd"], False)])
        systems.append([n, f"{len(row['completed_seeds'])}/10", *cells, stability["distinct_score_vectors"],
                        stability["distinct_decision_vectors"]])
        if row["events"]["near_constant_predictions"]["numerator"]:
            constants.append([n, _event(row, "constant_predictions"), _event(row, "near_constant_predictions"),
                              ", ".join(map(str, row["events"]["near_constant_predictions"]["positive_seeds"]))])
    lines += _table(["System", "Runs", "BA", "BA SD", "EO gap", "Gap SD", "Distinct scores", "Distinct decisions"], systems)
    lines += ["## Constant and near-constant decisions", ""]
    if constants:
        lines += ["The less frequent decision occurred on fewer than 2% of rows for the seeds below. "
                  "This includes constant decisions. All other completed systems had zero such seeds.", "",
                  *_table(["System", "Constant", "Near constant", "Near-constant seeds"], constants)]
    else:
        lines += ["No completed prediction was constant or near constant. Both decisions occurred on at least "
                  "2% of test rows for every completed run.", ""]
    lines += [
        "## Reading the downloads", "",
        f"The [endpoint file]({ds}-f-endpoints.tsv) preserves every planned training seed in columns 1000–1009, "
        "on the original metric scale. Blank entries are unavailable. Excluded runs and undefined metrics "
        "have separate counts and reasons. Matched means use seeds with both metrics defined. A draw with an "
        "undefined metric is invalid. Partial draws permit only a labelled conditional interval. Log-DI "
        "requires positive selection rates throughout. TO scores describe decision probabilities, so its "
        "outcome Brier scores are undefined.", "",
        f"The [event file]({EVENT_TSV}) includes zero-event intervals and the affected groups for recall "
        "losses. Fit failure rates use attempted fits. Blocked predictions never count as independent "
        "prediction failures.", "", *COMMAND]
    return "\n".join(lines)


def _overview(reports):
    lines = [
        "# T7 · How sensitive is adversarial debiasing to its training settings?", "",
        f"[All eight settings in one figure]({CHART}) · [Co-primary results by seed]({PRIMARY_TSV}) · "
        f"[Event counts and Wilson intervals]({EVENT_TSV}) · "
        "[Registered design](../../research/analysis_plan.md#6-procedures-by-experiment)", "",
        DESIGN, "", UNCERTAINTY, "",
        "## What changed against the neural control?", "",
        "At 150 epochs and weight 0.5, the EO gap widened on German Credit and narrowed on COMPAS. "
        "On Taiwan Credit the gap interval included zero, while on Adult Census the gap widened and BA fell. "
        "The same adversary weight can give different results across datasets.", ""]
    selected = {}
    for ds, r in reports.items():
        selected[ds] = {(i["contrast"], i["epochs"], i["weight"]): i for i in r["comparisons"]}
    rows = []
    for ds in DATASETS:
        row = selected[ds]["adb-nn", 150, .5]
        rows.append([DATASET_NAMES[ds], _summary(row, BA), _summary(row, GAP),
                     _summary(row, "group_0.recall"), _summary(row, "group_1.recall")])
    lines += _table(["150 epochs, weight 0.5", "BA difference", "EO gap difference", "Group 0 recall",
                     "Group 1 recall"], rows)
    lines += ["## Smaller gaps and lower group recall can coincide", "", RELIABILITY, ""]
    compas = [selected["compas"]["adb-nn", 150, w] for w in (.5, 1.)]
    if any(r["events"]["joint_improvement"]["numerator"] != 10 or
           any(v >= -.02 for v in r["endpoints"]["group_1.recall"]["block_values"].values()) for r in compas):
        raise ValueError("COMPAS event summary disagrees with the matched recall results")
    lines += ["On COMPAS, both settings below met the joint criterion on every seed. On each of those same "
              "seeds favorable-class recall fell by more than two points in the reference group (group 1). "
              "The rule limits the loss of overall BA and places no floor on group recall. The settings reuse "
              "the same ten seeds and test rows.", ""]
    lines += _table(["COMPAS at 150 epochs", "Joint improvement", "Recall loss", "Mean group 1 recall difference"],
                    [[f"Weight {r['weight']}", _event(r, "joint_improvement"), _event(r, "recall_deterioration"),
                      _summary(r, "group_1.recall")] for r in compas])
    lines += ["## Why the comparator matters", "",
              "On Adult Census, 50 epochs at weight 0.01 improved mean BA and narrowed the gap relative to "
              "the primary ADB setting. Against the 50-epoch NN, the same model lost BA while narrowing the gap. "
              "Each difference below uses all ten seeds.", ""]
    rows = []
    for contrast, name in (("adb-primary", "Primary ADB"), ("adb-nn", "Neural control")):
        row = selected["adult"][contrast, 50, .01]
        rows.append([name, _summary(row, BA), _summary(row, GAP), _event(row, "joint_improvement"),
                     _event(row, "recall_deterioration")])
    lines += _table(["Adult Census comparator", "BA difference", "EO gap difference", "Joint improvement",
                     "Recall loss"], rows)
    lines += ["## Complete grid against the epoch-matched control", "",
              "Each row subtracts NN from ADB. The primary setting appears in bold and uses the first ten "
              "of the thirty seeds in [Experiment A](experiment-a-c2.md). The tables below show event counts. "
              "Each dataset page includes "
              "Wilson intervals and all seven alternative comparisons against primary ADB.", ""]
    for ds in DATASETS:
        rows = []
        for e, w in GRID:
            r = selected[ds]["adb-nn", e, w]
            cells = _pair(r, False)
            if r["left"] == PRIMARY:
                cells = [f"**{v}**" for v in cells]
            rows.append(cells)
        lines += [f"### [{DATASET_NAMES[ds]}]({ds}-f.md)", "",
                  *_table(["Epochs", "Weight", "Pairs", "BA", "EO gap", "Joint improvement", "Recall loss"], rows, 0)]
    lines += ["## Postprocessing and coverage", "",
              "Calibrated equalized odds (CEO) and threshold optimization (TO) use the same fitted ADB parent "
              "for a given setting and seed. The CEO minus TO gap interval was above zero in all eight settings "
              "on each of COMPAS, Taiwan Credit and Adult Census. On German Credit seven intervals included zero. "
              "The one below zero at 150 epochs and weight 1.0 used only three matched seeds.", "",
              "Each failed CEO fit had a mixing probability above one and blocked one prediction. It removes "
              "a pair from both CEO versus ADB and CEO versus TO. TO and ADB single-system means retain all "
              "completed outputs. Counts below include NN controls, each shared across four settings.", ""]
    rows = []
    for ds, report in reports.items():
        systems = [s["accounting"] for s in report["systems"].values()]
        pairs = sum(len(r["paired_seeds"]) for r in report["comparisons"])
        rows.append([f"[{DATASET_NAMES[ds]}]({ds}-f.md)", f"{sum(s['completed'] for s in systems)}/260",
                     f"{pairs}/390", sum(s["failed_fits"] for s in systems), sum(s["blocked"] for s in systems),
                     f"[TSV]({ds}-f-endpoints.tsv)"])
    lines += _table(["All 39 comparisons", "Outputs", "Matched pairs", "CEO fit failures", "Blocked predictions",
                     "80 endpoints"], rows)
    lines += ["On COMPAS, TO after the 50-epoch ADB model at weight 1.0 predicted the favorable outcome for "
              "every test row at seed 1003. That run has zero EO gap and 50% BA. The dataset pages list all "
              "near-constant decisions. The [event file](experiment-f-events.tsv) identifies exclusions and "
              "individual seeds with group recall loss.", "", *COMMAND]
    return "\n".join(lines)


def _events(reports):
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow([*BASE, "event", "numerator", "evaluable", "rate", "wilson_lower_95", "wilson_upper_95",
                     "valid_only", "positive_seeds", "excluded", "triggered_by_seed"])
    for base, row in _rows(reports):
        for key, e in row["events"].items():
            writer.writerow([*base, key, e["numerator"], e["evaluable"], e["rate"], *(e["wilson95"] or [None, None]),
                             e["valid_only"], ",".join(map(str, e["positive_seeds"])), json.dumps(e["excluded"]),
                             json.dumps(e.get("triggered_by_seed", {}))])
    return out.getvalue()
