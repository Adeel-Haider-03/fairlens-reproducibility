"""Write the RQ1 table from verified T2 aggregates. No person-level inputs are needed."""
from collections import Counter
import csv
from io import StringIO

from research.registry import DATASETS, LADDER, LEGACY_FAMILIES
from scripts.reproduce import DATASET_NAMES
from scripts.t2_statistics import BA, GAP


STEPS = ("0 · Historical", "1 · Favorable outcome", "2 · Training-only transforms",
         "3 · One protected copy and actual methods", "4 · Separate random seeds",
         "5 · German age definition", "6 · Joint 60/20/20 split", "7 · One-hot encoding")
STAGES = {"baseline": "Baseline", "reweighing": "Reweighing", "adb": "ADB",
          "historical_guard": "Final policy"}


def _rows(data):
    return csv.DictReader(StringIO(data.decode("utf-8")), delimiter="\t")


def _table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(headers), line(["---"] + ["---:"] * (len(headers)-1)), *map(line, rows)])


def _match(rows):
    return f"{sum(r['status'] == 'match' for r in rows)}/{len(rows)}"


def _agreements(all_rows, evidence):
    fyp = [r for r in all_rows if r["source"] == "fyp"]
    paper = [r for r in all_rows if r["source"] == "paper" and r["status"] != "unavailable"]
    counts = evidence["counts"]
    for key in counts:
        if Counter(r["status"] for r in all_rows if r["source"] == key) != Counter(counts[key]):
            raise ValueError("Source comparison counts disagree")
    agreement = []
    for ds in DATASETS:
        group = [r for r in fyp if r["dataset"] == ds]
        agreement.append([DATASET_NAMES[ds], *(_match([r for r in group if r["stage"] == st])
                                               for st in STAGES), _match(group)])
    sd = sum(r["population_sd_matches"] == "True" for r in fyp)
    comparisons = []
    for family in LEGACY_FAMILIES:
        for st in ("adb", "historical_guard"):
            def value(rows):
                row, = [r for r in rows if r["dataset"] == "adult" and r["family"] == family
                        and r["stage"] == st and r["endpoint"] == "accuracy"]
                return row
            old, ref = value(fyp), value(paper)
            comparisons.append([family, STAGES[st], f"{float(old['source_value']):.4f}",
                                f"{float(old['reconstructed_at_precision']):.4f}",
                                f"{float(ref['source_value']):.4f}", f"{float(ref['rounded_once']):.4f}",
                                f"{100*float(ref['difference']):+.2f}"])
    return [
        f"**{_match(fyp)} archived FYP means matched at four decimals.** All baseline and reweighing means "
        f"matched. ADB and the final policy matched only on German Credit. For the original paper, "
        f"**{_match(paper)} comparable Table II entries matched** at that precision. "
        f"The remaining {counts['paper']['unavailable']} entries describe SMOTE, which Track L did not run.",
        "## Archived FYP",
        "Each cell counts matching means across four family labels and six endpoints. The same predictions can "
        "contribute to multiple cells. The endpoints are accuracy, balanced accuracy, statistical parity "
        "difference, disparate impact, average odds difference and signed equal opportunity difference.",
        _table(["Dataset", *STAGES.values(), "Total"], agreement),
        f"The archived code rounded each seed to four decimals, averaged those values and rounded again. "
        f"Rounding only once changes {evidence['fyp']['rounding_changes']} of the {len(fyp)} reconstructed means "
        f"at reporting precision. The archived population SD matched in {sd}/{len(fyp)} cells. "
        "The cache preserves aggregates, so it cannot establish that the same individual predictions were made.",
        "## Adult accuracy and the reported 96%",
        "The original [Loganathan et al. paper](https://doi.org/10.1109/TENSYMP63728.2025.11145004) "
        "reports separate rows for Reweigh + ADB and Reweigh + ADB + CEO in [Table II, page 6]"
        "(../../docs/phase2/t2_table_ii_2026-12-14.tsv). The cited 97.01% for XGBoost appears before CEO. "
        "The final row gives 96.57%. The reconstruction uses the historical guard for that final row.",
        "Accuracy columns are proportions. The first reconstruction uses FYP rounding. The second rounds "
        "the full-precision five-index mean once. The last column subtracts the paper value from that second "
        "reconstruction in percentage points.",
        _table(["Family", "Stage", "FYP", "Rebuilt for FYP", "Table II", "Rebuilt for II", "Δ vs II (pp)"],
               comparisons),
        "None of these eight reconstructed accuracies reached 96%. With the same inputs the historical ADB "
        "fits its own classifier and ignores the base family’s weights. The Adult rows therefore repeat across "
        "family labels. The paper leaves its seed count, aggregation, split ratio, balancing procedure and "
        "integration of ADB and CEO underspecified. The discrepancies describe these implementations. "
        "Their cause is unknown and they do not establish leakage.",
    ]


def _primary(data, expected):
    values = {}
    for row in _rows(data):
        if row["endpoint"] not in (BA, GAP):
            continue
        key = tuple(row[k] for k in ("dataset", "family", "rung", "stage", "endpoint"))
        if (key in values or row["metric_valid"] != "5" or row["valid_replicates"] != "10000"
                or row["interval_scope"] != "full"):
            raise ValueError(f"Unexpected co-primary result: {key}")
        values[key] = row
    if len(values) != expected:
        raise ValueError("Incomplete T2 co-primary coverage")
    return values


def _interval(row):
    return (f"{100*float(row['mean']):+.2f} "
            f"[{100*float(row['low_95']):+.2f}, {100*float(row['high_95']):+.2f}]")


def _ladder(files):
    systems = _primary(files["systems"], 1800)
    changes = _primary(files["changes"], 1568)
    d18 = _primary(files["d18"], 8)
    sections = [
        "## Cumulative corrections",
        "Each cell shows the final policy’s **balanced accuracy / equalized-odds gap**, both in percent, "
        "averaged over all five indices. Higher balanced accuracy and a smaller gap are favorable. "
        "The gap is the larger of the absolute group differences in true- and false-positive rates. "
        "The [system results](experiment-t2.tsv) also retain the baseline, reweighting, raw ADB and "
        "each of the three unguarded CEO candidates.",
        "The historical positive class is adverse for COMPAS, German Credit and Taiwan. Step 1 makes it "
        "favorable. Adult uses the favorable outcome throughout. Signed differences use group 0 minus group 1. "
        "When the event changes, directional measures such as disparate impact answer a different question.",
        "In German Credit, step 5 changes the reference group from age 25 or older to age over 25. "
        "Outside Germany this step reuses the step 4 outputs. Step 6 changes test membership, so the contrast "
        "across that step pairs indices only. Other adjacent comparisons share ordered test IDs. "
        "The steps accumulate in a fixed order and cannot isolate order-independent causal effects.",
    ]
    for ds in DATASETS:
        rows = []
        for rung, label in zip(LADDER, STEPS, strict=True):
            cells = []
            for family in LEGACY_FAMILIES:
                key = ds, family, rung, "historical_guard"
                cells.append(" / ".join(f"{100*float(systems[key + (metric,)]['mean']):.2f}"
                                        for metric in (BA, GAP)))
            rows.append([label, *cells])
        sections.extend([f"### {DATASET_NAMES[ds]}", _table(["Step", *LEGACY_FAMILIES], rows)])
        if ds == "adult":
            edge = [changes["adult", f, "onehot", "historical_guard", k]
                    for k in (BA, GAP) for f in LEGACY_FAMILIES]
            if any(r["mean"] != edge[i//4*4]["mean"] for i, r in enumerate(edge)):
                raise ValueError("Unexpected Adult family-specific final policy change")
            sections.append(f"Moving from the joint split to one-hot encoding changed Adult balanced accuracy "
                            f"by {_interval(edge[0])} points and the gap by {_interval(edge[4])} points. "
                            "Brackets show exploratory pointwise 95% intervals over the five matched indices.")
        elif ds == "german":
            sections.append("The smaller validation group never reached the guard’s minimum of 50. "
                            "Every German policy result is the reweighted model. In particular, the archived "
                            "German final-row agreement comes from the reweighted fallback.")
    rows = []
    for family in LEGACY_FAMILIES:
        row = [family]
        for k in (BA, GAP):
            r = d18["adult", family, "d18", "d18_baseline", k]
            row.extend([f"{100*float(r['right_mean_matched']):.2f}", f"{100*float(r['left_mean_matched']):.2f}",
                        _interval(r)])
        rows.append(row)
    sections.extend([
        "## Adult class balancing (D18)",
        "D18 samples minority-class training rows with replacement at seed 6000 until the two classes have "
        "equal counts. It preserves the historical validation and test rows. Each balanced baseline is paired "
        "with its unbalanced baseline on the same model seed and split. Means are percentages. Changes are "
        "balanced minus unbalanced in percentage points with exploratory pointwise 95% intervals.",
        _table(["Family", "BA before", "BA after", "BA change", "Gap before", "Gap after", "Gap change"], rows),
        "All four families gained mean balanced accuracy and had a wider mean equalized-odds gap. "
        "For RF the gap interval crosses zero. This branch tests one possible balancing rule under the "
        "historical preprocessing. It cannot identify the rule used in the original paper.",
    ])
    return sections


def render(report, files, name):
    inputs = report["inputs"]
    n = inputs["overall"]
    history = inputs["attempt_history"]
    sparse = Counter(r["interval_scope"] for r in _rows(files["systems"]))
    if sum(sparse.values()) != report["files"]["systems"]["rows"]:
        raise ValueError("T2 system row count differs")
    sections = [
        "# T2 · Historical reconstruction and cumulative corrections",
        "**RQ1** · Which results can be reconstructed, and what changes under the corrected protocol?",
        *_agreements(list(_rows(files["sources"])), report["comparison"]),
        *_ladder(files),
        "## Coverage and interpretation",
        f"The analysis checked {n['tasks']} tasks and recomputed {inputs['test_metrics_recomputed']:,} distinct "
        f"test metric records from the saved predictions. The 580 ladder tasks cover 640 memberships. "
        f"The {n['aliased_memberships']} shared memberships add no fits. The 20 D18 pairs are separate. "
        f"The {n['successful_stages']:,} resolved stages comprise {n['successful_predictor_requests']:,} "
        f"predictor outputs, {n['raw_ceo_success']:,} raw CEO candidates and {n['guard_decisions']} decisions.",
        f"The historical policy fell back to reweighing {n['guard_fallbacks']} times, including all 160 German "
        f"decisions and four on COMPAS. The raw results include {n['below_support_raw_ceo']} candidates below "
        f"the support gate and {n['out_of_range_mix_rates']} with a mixing rate outside [0, 1]. These sets "
        "overlap. The policy selected none with out-of-range rates. Retaining these records documents "
        "historical behavior and does not validate the rates as probabilities.",
        f"Of {history['total_predictor_attempts']:,} predictor attempts, one Taiwan LightGBM ADB worker "
        "was interrupted on joint split s3. Its three CEO requests and the guard were initially blocked. "
        "The [verified recovery](../../docs/phase2/legacy_completion_2026-12-14.json) contributed those five "
        "stages and one extra predictor launch. It reused both original LightGBM fits. No index was dropped.",
        "The estimates condition on these datasets, partition rules and training assignments. Each system "
        "mean resamples five legacy indices. Contrasts resample matched indices and subtract the earlier "
        "value within each pair. Each uses 10,000 NumPy PCG64 draws at seed 4000 and linear percentile "
        "limits. Intervals are exploratory and pointwise. Overlapping test sets do not constitute independent cohorts.",
        "## Reading the exports",
        "- [System results](experiment-t2.tsv) cover 900 conditions × 80 endpoints, including the five observations "
        "s0–s4, sample SD, median, empirical quantiles, range and intervals. Legacy indices correspond to seeds "
        "42–46. Columns named favorable in the evaluator refer to coded class 1. Use positive_outcome for its "
        "meaning. The columns for class 0 reverse accordingly.",
        "- [Adjacent differences](experiment-t2-changes.tsv) cover 784 paired comparisons × seven endpoints. "
        "They include all three raw candidates. A zero on an aliased step is fixed by reuse. The "
        "[D18 differences](experiment-t2-d18.tsv) cover four families × 80 endpoints.",
        "- [Source comparisons](experiment-t2-sources.tsv) contain every reported value, reconstructed mean, "
        "source precision, difference and comparability note for the mapped FYP stages and Table II.",
        "- [Assignments](experiment-t2-assignments.tsv) identify each stage’s actual source, seed roles, test ID "
        "digest, prediction hashes and recovery status. Counts in the summary files refer to the condition on "
        "that row. Do not sum repeated endpoint or alias counts. Initially blocked children are counted separately "
        "from failed attempts.",
        f"Across the {sum(sparse.values()):,} system and endpoint combinations, {sparse['full']:,} have "
        f"full intervals, {sparse['valid_only']:,} have valid-only intervals and {sparse['unavailable']:,} "
        "have no interval. Blank observations retain a reason in undefined_reasons. Intervals with undefined draws are labelled "
        "valid_only and include valid and undefined draw counts. With fewer than two valid values the interval "
        "is omitted. Log-DI requires positive rates throughout. No offset was added to DI.",
        "## Reproduction",
        f"[Evidence and checksums]({name}) · [Analysis plan](../../research/analysis_plan.md#6-procedures-by-experiment) "
        "· [Source limitations](../../docs/phase0/protocol_reconstruction.md)",
        "From the repository root in the reference environment, run `python -B -m scripts.experiment_t2 --verify` "
        "to check the aggregate files and regenerate this page in memory. Run `python -B -m scripts.experiment_t2` "
        "on laptop A to rebuild from the private archive and saved predictions. Neither command fits a model.",
    ]
    return ("\n\n".join(sections)+"\n").encode("utf-8")
