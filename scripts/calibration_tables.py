"""Experiment A CEO input calibration tables, seed-level Brier scores and reference bins."""
import csv
from hashlib import sha256
from io import StringIO

from research.registry import CORE
from scripts.calibration_a import DATASETS, EDGES, GROUPS, PARTS, SEEDS, _content, _linked
from scripts.d_tables import _table
from scripts.reproduce import DATASET_NAMES, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


STEM = "experiment-a-calibration"
FIELDS = ["n", "favorable", "mean_score", "observed_rate", "score_minus_rate"]
GROUP_NAMES = {
    "german": ("applicants aged 25 or younger", "applicants older than 25", "good credit risk"),
    "compas": ("the other recorded race categories", "the Caucasian category", "no recorded two-year recidivism"),
    "taiwan": ("clients recorded as female", "clients recorded as male", "no default next month"),
    "adult": ("the other recorded race categories", "the White category", "income above $50K"),
}


def _validate(ds, r, reg):
    if (r["dataset"] != ds or r["experiment"] != "A" or r["analysis"] != "CEO parent calibration"
            or r["analysis_snapshot"] != reg["snapshot"] or r["manifest_id"] != reg["manifest_id"]
            or (r["split_seed"], r["prediction_seed"], r["binning"]["training_seed"]) != (2000, 3000, 1000)
            or r["score_semantics"] != "outcome_probability" or r["training_seeds"] != list(SEEDS)
            or r["binning"]["edges"] != list(EDGES) or set(r["runs"]) != set(CORE)
            or r["runs"].keys() != r["summaries"].keys()):
        raise ValueError(f"Incompatible calibration design for {ds}")
    for n in CORE:
        if (set(r["runs"][n]) != set(map(str, SEEDS)) or r["accounting"][n]["completed"] != len(SEEDS)
                or set(r["summaries"][n]) != set(PARTS)):
            raise ValueError(f"Incomplete calibration inventory for {ds} {n}")
        for s, rec in r["runs"][n].items():
            if set(rec["partitions"]) != set(PARTS):
                raise ValueError("Expected both validation and test data")
            for part, cells in rec["partitions"].items():
                if set(cells) != set(GROUPS) or sum(c["n"] for c in cells.values()) != r[part + "_rows"]:
                    raise ValueError(f"Unexpected group support for {ds} {part}")
                for g, cell in cells.items():
                    summary = r["summaries"][n][part][g]
                    if (any(cell[k] != summary[k] for k in ("n", "favorable", "observed_rate"))
                            or not 0 <= cell["brier_score"] <= 1 or len(cell.get("bins", [])) != (10 if s == "1000" else 0)):
                        raise ValueError(f"Invalid calibration group for {ds} {part} {n} {s} {g}")


def verified_reports(folder):
    """Open the single checksum-linked report on each dataset page."""
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    for ds in DATASETS:
        r, source = _linked(folder, f"{ds}-a-calibration")
        _validate(ds, r, reg)
        yield ds, r


def _rows(reports):
    for ds, r in reports.items():
        for n in CORE:
            for s in map(str, SEEDS):
                for part in PARTS:
                    for g in GROUPS:
                        group = r["runs"][n][s]["partitions"][part][g]
                        yield [ds, n, s, part, g], group, r


def _tsv(headers, data):
    out = StringIO()
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(data)
    return out.getvalue()


def _exports(reports):
    runs, bins, summaries = [], [], []
    for base, cell, r in _rows(reports):
        ds, parent, s, part, g = base
        post = f"CEO({parent})"
        item, child = r["inputs"][parent][s], r["inputs"][post][s]
        runs.append([*base, *(cell[k] for k in FIELDS), cell["brier_score"], child["fit_status"],
                     child["prediction_status"], item["prediction_run_id"], child["fit_run_id"]])
        if s == "1000":
            for b in cell["bins"]:
                bins.append([*base, b["index"], b["lower"], b["upper"], *(b[k] for k in FIELDS)])
            summary = r["summaries"][parent][part][g]
            d, boot = summary["descriptives"], summary["bootstrap"]
            counts = r["accounting"][parent]
            summaries.append([ds, parent, part, g, summary["n"], summary["favorable"], d["metric_valid"],
                              d["mean_on_valid_runs"], d["sample_sd"], d["median"], d["quantile_0.025"],
                              d["quantile_0.975"], *d["range"], *(summary["interval"] or (None, None)),
                              boot["valid_replicates"], summary["verified_fixed"], r["accounting"][post]["failed_fits"],
                              summary["observed_rate"], summary["mean_score"], summary["score_minus_rate"],
                              boot["undefined_replicates"], *(counts[k] for k in ("planned", "attempted", "completed",
                                                                                   "failed", "blocked"))])
    fields = ["dataset", "parent", "training_seed", "partition", "group"]
    return {
        "runs": _tsv([*fields, *FIELDS, "brier_score", "ceo_fit_status", "ceo_prediction_status",
                      "parent_run_id", "ceo_fit_run_id"], runs),
        "bins": _tsv([*fields, "index", "lower", "upper", *FIELDS], bins),
        "summary": _tsv(["dataset", "parent", "partition", "group", "n", "favorable", "metric_valid", "mean",
                         "sample_sd", "median", "quantile_0.025", "quantile_0.975", "min", "max", "lower_95",
                         "upper_95", "valid_replicates", "verified_fixed", "failed_ceo_fits", "observed_rate",
                         "mean_score", "score_minus_rate", "undefined_replicates", "planned", "attempted",
                         "completed", "failed", "blocked"], summaries),
    }


DOWNLOADS = (f"[Individual runs]({STEM}-runs.tsv) · [Brier summaries]({STEM}-summary.tsv) · "
             f"[Counts and coordinates for every bin]({STEM}-bins.tsv)")
DESIGN = (
    "The six parent models supply favorable-outcome probabilities to calibrated equalized odds (CEO). "
    "Experiment A uses split s0, training seeds 1000–1029 and prediction seed 3000. The parent scores "
    "come before postprocessing. CEO uses validation scores and labels to fit its mixing rule. Test rows "
    "are held out from that step. All parent runs count, including those with a failed CEO fit."
)
METHODS = (
    "B and RW denote baseline and reweighted training. LR is logistic regression and RF a random forest. "
    "NN is the neural control and ADB is adversarial debiasing. Group 1 is the reference group."
)
BINNING = (
    "The [plan](../../research/analysis_plan.md#4-endpoints) specifies ten bins for the reference fit "
    "(training seed 1000). We used equal widths. Each bin includes its lower edge and excludes its upper "
    "edge, except that the last includes 1. A score of 0.3 enters the bin starting at 0.3. "
    "Each point pairs the mean score with the observed favorable fraction in that bin. Above the diagonal "
    "the model underpredicted the favorable rate. Empty bins have zero rows, blank coordinates and no point. "
    "Small bins can give very unstable rates."
)
BRIER = (
    "The Brier score averages the squared difference between each original probability and the binary "
    "outcome. Lower values mean smaller probability errors. Discrimination and outcome prevalence also "
    "affect the [Brier score](https://scikit-learn.org/stable/modules/calibration.html), so it cannot "
    "establish calibration on its own. The diagrams show where predicted and observed rates differ."
)
INTERVALS = (
    "Means give each parent run equal weight. Brackets show pointwise 95% percentile intervals from "
    "10,000 draws of runs with replacement (NumPy PCG64, seed 4000). Validation and test rows stay fixed. "
    "These intervals describe training variation only. Both LR paths use deterministic preprocessing and "
    "the pinned L-BFGS solver. All 30 score and decision vectors agree within each LR model and partition. "
    "Fixed denotes one conditional value. The JSON includes the bootstrap checks for these models."
)
REPRODUCE = [
    "## Reproduction", "",
    "Run from the repository root in the reference environment with the saved campaign, linked A reliability "
    "and C5 reports, and B and P results available. Both commands use existing predictions.", "",
    "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.calibration_a",
    r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_calibration", "```", "",
]


def _mean(s):
    value = f"{s['descriptives']['mean_on_valid_runs']:.4f}"
    if s["verified_fixed"]:
        return value + " fixed"
    lo, hi = s["interval"]
    return f"{value} [{lo:.4f}, {hi:.4f}]"


def _delta(cell):
    return f"{100 * cell['score_minus_rate']:+.2f}".replace("-", "−")


def _support(r):
    bins = [b for n in CORE for p in PARTS for g in GROUPS
            for b in r["runs"][n]["1000"]["partitions"][p][g]["bins"]]
    return sum(b["n"] == 0 for b in bins), sum(0 < b["n"] < 5 for b in bins)


def _dataset(r, filename):
    ds = r["dataset"]
    title = DATASET_NAMES[ds]
    g0, g1, outcome = GROUP_NAMES[ds]
    empty, small = _support(r)
    lines = [
        f"# {title} · Calibration of the inputs to CEO", "",
        f"[Experiment A calibration]({STEM}.md) · [Reliability diagrams](../figures/{ds}-a-calibration.png) · "
        f"[Full results and input checksums]({filename})", "", DOWNLOADS, "", DESIGN, "",
        f"The favorable outcome is **{outcome}**. Group 0 covers {g0} and group 1 covers {g1}. "
        "[Dataset definitions and limitations](../../docs/phase0/dataset_verification.md)", "", METHODS, ""]
    if ds == "compas":
        lines += ["The original cohort includes age measures recorded after screening. This is a retrospective "
                  "analysis. [COMPAS timing limitations](compas-d21.md)", ""]
    lines += ["## Group coverage", ""]
    rows = []
    for part in PARTS:
        for g in GROUPS:
            d = r["summaries"]["B-LR"][part][g]
            rows.append([part.title(), g, f"{d['n']:,}", f"{d['favorable']:,}", f"{d['observed_rate']:.2%}"])
    lines += _table(["Partition", "Group", "Rows", "Favorable", "Favorable rate"], rows)
    lines += ["Each parent uses these same rows. Repeated fits do not increase the number of observations.", "",
              "## Probability errors across all 30 training seeds", "", BRIER, "", INTERVALS, ""]
    for part in PARTS:
        rows = []
        for n in CORE:
            groups = r["summaries"][n][part]
            rows.append([n, *[_mean(groups[g]) for g in GROUPS],
                         *(f"{groups[g]['descriptives']['sample_sd']:.4f}" for g in GROUPS)])
        lines += [f"### {part.title()} Brier scores", "",
                  *_table(["Parent", "Group 0 mean", "Group 1 mean", "Group 0 SD", "Group 1 SD"], rows)]
    lines += ["## Do the average probabilities agree with the observed rates?", "",
              "The differences below subtract the observed group rate from the mean score, in percentage points. "
              "Positive values indicate overprediction of the favorable outcome. Errors in individual bins can "
              "cancel in the average. The downloadable summary includes the means and empirical quantiles of "
              "the Brier scores as well as the mean probabilities.", ""]
    rows = [[n, *(_delta(r["summaries"][n][p][g]) for p in PARTS for g in GROUPS)] for n in CORE]
    lines += _table(["Parent", "Validation group 0", "Validation group 1", "Test group 0", "Test group 1"], rows)
    lines += ["## Reliability diagrams at seed 1000", "", BINNING, "",
              f"Of 240 bins, {empty} are empty and {small} contain one to four rows.", "",
              f"![{title} validation and test reliability diagrams by group and parent]"
              f"(../figures/{ds}-a-calibration.png)", "", "## Parent coverage and downstream failures", "",
              "Each row represents 30 attempted parent fits, 30 completed parent predictions and 30 attempted "
              "CEO fits. A failed CEO fit blocks its prediction request. The links show the corresponding "
              "[C5 comparisons](experiment-a-c5.md).", ""]
    counts = []
    for n in CORE:
        a = r["accounting"][f"CEO({n})"]
        failures = [s for s, item in r["inputs"][f"CEO({n})"].items() if item["fit_status"] == "failed"]
        counts.append([f"[{n}]({ds}-a-c5-ceo-{n.lower()}.md)", r["accounting"][n]["completed"], a["failed_fits"],
                       a["blocked"], a["completed"], ", ".join(failures) or "—"])
    lines += _table(["Parent", "Parent runs", "CEO fits failed", "Blocked", "CEO outputs", "Failed training seeds"], counts)
    lines += REPRODUCE
    return "\n".join(lines)


def _overview(reports):
    compas = reports["compas"]["runs"]["B-RF"]["1000"]["partitions"]
    overall = compas["test"]["0"]
    lines = [
        "# Experiment A · How well calibrated were the inputs to calibrated equalized odds?", "", DOWNLOADS, "",
        "**The COMPAS baseline forest made large errors at both ends of its score range, even though the "
        "average score was close to the observed rate.** At training seed 1000, the average predicted "
        f"probability of no recorded two-year recidivism in test group 0 was {overall['mean_score']:.2%}. "
        f"The observed rate was {overall['observed_rate']:.2%} ({overall['favorable']} of {overall['n']}). "
        f"In the lowest bin the model underpredicted the favorable rate by {-100*overall['bins'][0]['score_minus_rate']:.2f} "
        f"percentage points. In the highest bin it overpredicted by {100*overall['bins'][9]['score_minus_rate']:.2f} points.", "",
        "## What the group average hides", "",
        "The rows below show the first and last bins of the same baseline forest at seed 1000. "
        "The final column subtracts the observed rate from the mean score in percentage points. "
        "The pattern appears in both partitions and both groups.", ""]
    rows = []
    for part in PARTS:
        for g in GROUPS:
            for index, label in ((0, "[0, 0.1)"), (9, "[0.9, 1]")):
                cell = compas[part][g]["bins"][index]
                if not cell["n"] or (cell["score_minus_rate"] < 0) != (index == 0):
                    raise ValueError("COMPAS bin results disagree with the example")
                rows.append([part.title(), g, label, f"{cell['favorable']}/{cell['n']}",
                             f"{cell['mean_score']:.2%}", f"{cell['observed_rate']:.2%}", _delta(cell)])
    lines += _table(["COMPAS", "Group", "Score bin", "Favorable / rows", "Mean score", "Observed", "Difference"], rows, 3)
    lines += [
        "Group 1 is the source's Caucasian category. Group 0 combines the other recorded race categories. "
        "These are historical observations with [known timing limitations](compas-d21.md). "
        "The bins describe a single fit. [All COMPAS diagrams](../figures/compas-a-calibration.png)", "",
        "## Four datasets and six parent models", "", DESIGN, "", METHODS, "", BRIER, "",
        "Each dataset page contains 24 diagrams covering both partitions and both groups for every parent. "
        "The last two columns count bins across these diagrams. All nonempty bins are shown.", ""]
    coverage = []
    for ds, r in reports.items():
        failed = sum(r["accounting"][f"CEO({n})"]["failed_fits"] for n in CORE)
        completed = sum(r["accounting"][n]["completed"] for n in CORE)
        coverage.append([f"[{DATASET_NAMES[ds]}]({ds}-a-calibration.md)",
                         f"[Diagrams](../figures/{ds}-a-calibration.png)", f"{completed}/180",
                         failed, *_support(r)])
    lines += _table(["Dataset tables", "Reference fit", "Parent runs", "Failed CEO fits", "Empty bins", "Bins with 1–4 rows"],
                    coverage, 2)
    lines += ["On German Credit, the comparison group has only 38 rows in each partition. All 32 CEO fit "
              "failures occurred on this dataset and each blocked one CEO prediction. The analysis retains "
              "all affected parent runs, including 17 B-RF, 14 RW-RF and one ADB run. "
              "[Postprocessing outcomes](experiment-a-c5.md)", "", BINNING, "",
              "## Test Brier scores across training seeds", "", INTERVALS, ""]
    for ds, r in reports.items():
        g0, g1, outcome = GROUP_NAMES[ds]
        lines += [f"### [{DATASET_NAMES[ds]}]({ds}-a-calibration.md)", "",
                  f"The outcome is {outcome}. Group 0 covers {g0} and group 1 covers {g1}.", ""]
        rows = []
        for n in CORE:
            d = r["summaries"][n]["test"]
            rows.append([n, _mean(d["0"]), _mean(d["1"]), *(_delta(d[g]) for g in GROUPS)])
        lines += _table(["Parent", "Group 0 Brier", "Group 1 Brier", "Score − rate, group 0 (pp)",
                         "Score − rate, group 1 (pp)"], rows)
    lines += [
        "The last two columns compare average predicted probability with the observed favorable fraction, "
        "in percentage points. For example, on German Credit RW-LR overpredicted group 0's favorable rate "
        "by 14.09 points on test rows and 10.33 points on validation rows. With only 38 rows per partition, "
        "neither difference establishes a population effect.", "",
        "## What these diagnostics establish", "",
        "The [calibrated equalized odds argument](https://proceedings.neurips.cc/paper_files/paper/2017/file/b8b9c74ac526fffbeb2d39ab038d1cd7-Paper.pdf) "
        "starts from scores calibrated within groups and considers a single error cost. The study's CEO "
        "implementation uses a weighted cost on validation probabilities. A successful fit means the mixing "
        "rule was feasible for those data. It gives no guarantee that the inputs were calibrated or that the "
        "thresholded test decisions equalized both error rates. The diagrams give a finite-sample check of "
        "that input assumption. Errors can also cancel within a bin.", "",
        "The run file records the original group counts, means, Brier scores and downstream fit status. "
        "The summary file includes seed spread, quantiles, draw counts and conditional intervals. "
        "The bin file retains all ten positions, including empty ones. All three use probabilities on the "
        "0–1 scale. Each dataset page links to the corresponding checksummed JSON evidence.", "", *REPRODUCE]
    return "\n".join(lines)


def publish(reports, folder):
    if set(reports) != set(DATASETS):
        raise ValueError("Expected four calibration reports")
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    ordered = {}
    for ds in DATASETS:
        r, name = reports[ds]
        content = _content(r)
        if (name != f"{ds}-a-calibration-{sha256(content).hexdigest()[:16]}.json"
                or (folder / name).read_bytes() != content):
            raise ValueError(f"Calibration evidence changed for {ds}")
        _validate(ds, r, reg)
        ordered[ds] = r
    files = {f"{STEM}-{k}.tsv": data for k, data in _exports(ordered).items()}
    for ds, r in ordered.items():
        files[f"{ds}-a-calibration.md"] = _dataset(r, reports[ds][1])
    files[f"{STEM}.md"] = _overview(ordered)
    for name, data in files.items():
        atomic_write(folder / name, data.encode())
    return folder / f"{STEM}.md"
