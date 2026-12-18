"""Aggregate-only exports for the four controlled cohorts and their saved partitions."""
import csv
from io import StringIO

from research.data import DATASET_IDS
from research.splits import PARTITIONS, SPLIT_SEEDS
from scripts.reproduce import DATASET_NAMES
from scripts.t1_inputs import CELLS


COHORT_FILE = "experiment-t1.tsv"
PARTITION_FILE = "experiment-t1-splits.tsv"
GROUP_ZERO = {"adult": "All other recorded races", "compas": "All other recorded races",
              "german": "Age ≤25", "taiwan": "SEX=2 (female in UCI source coding)"}


def _check_counts(counts, rows):
    if (set(counts) != set(CELLS) or any(type(v) is not int or v <= 0 for v in counts.values())
            or sum(counts.values()) != rows):
        raise ValueError("Missing or inconsistent T1 group and outcome counts")


def _validate(report):
    if (set(report["datasets"]) != set(DATASET_IDS) or report["split_manifests_checked"] != 40
            or report["partitions_checked"] != 120):
        raise ValueError("T1 requires four datasets and 120 partitions")
    manifests = set()
    for ds, r in report["datasets"].items():
        counts = r["group_label_counts"]
        _check_counts(counts, r["retained_rows"])
        if (r["source_rows"] != r["retained_rows"] + r["excluded_missing_label_or_group"]
                or r["excluded_missing_label_or_group"] != 0
                or r["favorable_rows"] != counts["a0_y1"] + counts["a1_y1"]
                or r["reference_rows"] != counts["a1_y0"] + counts["a1_y1"]):
            raise ValueError(f"{ds}: cohort totals disagree")
        for seed, split in zip(SPLIT_SEEDS, r["splits"], strict=True):
            if (split["split_seed"] != seed or split["split_id"] != f"s{seed - 2000}"
                    or split["split_manifest_id"] in manifests or split["entity_blocking_used"] != (ds == "adult")):
                raise ValueError(f"{ds}: invalid split identity or blocking")
            manifests.add(split["split_manifest_id"])
            parts = split["partitions"]
            if (set(parts) != set(PARTITIONS) or sum(p["entities"] for p in parts.values()) != r["entities"]
                    or any(sum(p["group_label_counts"][c] for p in parts.values()) != counts[c] for c in CELLS)):
                raise ValueError(f"{ds}: partition totals disagree")
            for name, p in parts.items():
                _check_counts(p["group_label_counts"], p["rows"])
                if p["rows"] - p["entities"] != p["rows_in_repeated_blocks"] - p["repeated_blocks"]:
                    raise ValueError("Inconsistent repeated block counts")
                if ds == "compas" and name == "test":
                    retained = p["d21"]["group_label_counts"]
                    _check_counts(retained, p["d21"]["row_count"])
                    if any(retained[c] > n or (c.endswith("y1") and retained[c] != n)
                           for c, n in p["group_label_counts"].items()):
                        raise ValueError("D21 may only exclude recorded recidivists from test")
                elif "d21" in p:
                    raise ValueError("D21 applies only to COMPAS test rows")


def _tsv(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _exports(cohorts):
    summary, partitions = [], []
    for ds in DATASET_IDS:
        r = cohorts[ds]
        keys = ("source_rows", "excluded_missing_label_or_group", "retained_rows", "entities",
                "feature_count_without_protected", "missing_predictor_rows", "target_column", "favorable_local_value",
                "favorable_meaning", "favorable_rows", "reference_meaning", "reference_rows")
        summary.append({"dataset": ds, **{k: r[k] for k in keys}, "comparison_meaning": GROUP_ZERO[ds],
                        **r["group_label_counts"], "entity_policy": r["entity_policy"],
                        "source_page": r["source_page"], "raw_sha256": r["raw_sha256"]})
        for s in r["splits"]:
            binding = {k: s[k] for k in ("split_id", "split_seed", "split_manifest_id", "split_file_sha256",
                                         "method", "entity_blocking_used")}
            for name in PARTITIONS:
                p = s["partitions"][name]
                d21 = p.get("d21", {})
                partitions.append({"dataset": ds, **binding, "partition": name, "rows": p["rows"],
                                   "entities": p["entities"], **p["group_label_counts"],
                                   "repeated_blocks": p["repeated_blocks"],
                                   "rows_in_repeated_blocks": p["rows_in_repeated_blocks"],
                                   "d21_retained_test_rows": d21.get("row_count"),
                                   **{"d21_" + k: d21.get("group_label_counts", {}).get(k) for k in CELLS}})
    return {COHORT_FILE: _tsv(summary), PARTITION_FILE: _tsv(partitions)}


def _span(values):
    values = list(values)
    lo, hi = min(values), max(values)
    return f"{lo:,}" if lo == hi else f"{lo:,}–{hi:,}"


def _pooled(r):
    return ", ".join(f"{race} ({n:,})" for race, n in sorted(r["details"]["race_counts"].items())
                     if race != r["reference_meaning"])


def _overview(cohorts, evidence):
    total = sum(d["retained_rows"] for d in cohorts.values())
    rows, supports = [], []
    for ds in DATASET_IDS:
        r = cohorts[ds]
        name = DATASET_NAMES[ds]
        counts = " | ".join(f"{r['group_label_counts'][k]:,}" for k in CELLS)
        rows.append(f"| [{name}]({r['source_page']}) | {r['source_rows']:,} | {r['retained_rows']:,} | "
                    f"{r['favorable_meaning']} | {r['reference_meaning']} | {counts} |")
        parts = [s["partitions"] for s in r["splits"]]
        sizes = " | ".join(_span(p[k]["rows"] for p in parts) for k in PARTITIONS)
        minima = " / ".join(f"{min(min(p[k]['group_label_counts'].values()) for p in parts):,}" for k in PARTITIONS)
        overlap = r["test_overlap"]
        supports.append(f"| {name} | {sizes} | {minima} | {overlap['min_rows']:,}–{overlap['max_rows']:,} |")

    adult, compas, german, taiwan = (cohorts[ds] for ds in DATASET_IDS)
    a, c, g, t = (cohorts[ds]["details"] for ds in DATASET_IDS)
    missing = adult["missing_predictor_counts"]
    codes = t["unusual_codes"]
    crossing = _span(s["coincident_pairs_across_partitions"] for s in taiwan["splits"])
    retained = _span(s["partitions"]["test"]["d21"]["row_count"] for s in compas["splits"])
    support = _span(sum(s["partitions"]["validation"]["group_label_counts"][k] for k in ("a0_y0", "a0_y1"))
                    for s in german["splits"])
    return "\n".join([
        "# Table T1 · Cohorts, group definitions and split support", "",
        f"All **{total:,} source rows** had a recorded outcome and group, so the four controlled cohorts "
        "had zero exclusions. Imputation for missing predictors used training data only.", "",
        f"[Cohort counts]({COHORT_FILE}) · [All 120 partitions with split IDs and checksums]({PARTITION_FILE}) · "
        f"[Aggregate evidence and source hashes]({evidence})", "",
        "## Who is counted", "",
        "A1 denotes the reference group and A0 the comparison group. The favorable outcome is y1. "
        "It corresponds to income above $50,000 on Adult and local target code 0 on all three risk datasets. "
        "The four count columns show the joint distribution before splitting.", "",
        "| Source | Source rows | Retained | Favorable outcome (y1) | Reference (A1) | A0 y0 | A0 y1 | A1 y0 | A1 y1 |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |", *rows, "",
        f"Adult pools {_pooled(adult)} in A0. COMPAS pools {_pooled(compas)}. These source categories "
        "can have different outcomes within each pool. The binary gaps cannot describe differences between "
        "the pooled categories. German A0 covers ages ≤25 and Taiwan A0 is SEX=2 (female in the source).", "",
        "## Support across ten splits per dataset", "",
        "Each split targets 60% training, 20% validation and 20% test, stratified by group and outcome. "
        "Entries give the observed size or range across seeds 2000–2009. The minimum column gives the "
        "smallest group-by-outcome cell for each partition. Test overlap counts rows shared by two test sets "
        "across the 45 pairs of splits within each dataset.", "",
        "| Dataset | Training | Validation | Test | Minimum cell, train / validation / test | Test overlap |",
        "| --- | ---: | ---: | ---: | ---: | ---: |", *supports, "",
        "All 480 cells contained observations. Each row appeared exactly once within each split. No declared "
        "identity block crossed partitions. The ten test sets overlap, so results across splits describe "
        "partition variability within each dataset.", "",
        f"**German Credit has only {support} validation rows aged 25 or younger in every split.** This forces "
        "fallback at thresholds 50 and 100 under the [validation guard](experiment-a-c7.md).", "",
        "## Identity and coding limitations", "",
        "**German Credit.** "
        f"The {g['aligned_feature_count']} non-age fields uniquely aligned every row to the UCI file. "
        "UCI class 1 maps to local `credit_risk=0` and favorable y1. Changing the historical age ≥25 rule "
        f"to age >25 moves {g['changed_group_rows']} rows from A1 to A0, including {g['favorable_at_25']} "
        f"good risks. A1 falls from {g['legacy_reference_count']} to {g['controlled_reference_count']}. "
        "The features retain personal status and sex. Raw age and the historical binary flag are excluded.", "",
        f"**Adult Census.** The pooled source files contain {a['repeated_blocks']} repeated blocks "
        f"({a['block_sizes']['2']} pairs and {a['block_sizes']['3']} triples). Their {a['repeated_rows']} rows "
        f"include {adult['retained_rows'] - adult['entities']} extra copies. Matching uses every recorded field, "
        "including missingness. There is no verified person identifier. Five grouped folds keep these blocks "
        "intact, with three folds for training and one each for validation and test. The other datasets use "
        "two stratified shuffles.", "",
        f"Adult has {adult['missing_predictor_rows']:,} rows with missing predictors. The missing values include "
        f"{missing['workclass']:,} for workclass, {missing['occupation']:,} for occupation and "
        f"{missing['native_country']:,} for native country. The predictors include sex and the survey weight "
        "`fnlwgt`. Each row contributes equally to the reported cohort counts.", "",
        f"**Taiwan Credit.** Distinct source IDs define distinct blocks. Of {t['identical_non_id_pairs']} pairs "
        f"matching on every other field, including outcome, {crossing} straddle partitions per split. "
        f"Of {t['matching_predictors_and_sex']} groups matching on predictors and sex, "
        f"{t['matching_with_different_outcomes']} contain different outcomes. ID is excluded from predictors.", "",
        "Taiwan education codes 0, 5 and 6 and marriage code 0 remain separate categories. The six repayment fields "
        "retain the numerical order −2 < −1 < 0. UCI gives no meaning for −2 or 0 in its short dictionary. "
        f"`PAY_0` contains {codes['PAY_0']['-2']:,} and {codes['PAY_0']['0']:,} such entries, respectively.", "",
        "## COMPAS and the screening-date sensitivity", "",
        f"The primary analysis uses all {compas['retained_rows']:,} unique source IDs. Among "
        f"{c['through_cutoff']:,} screenings through 1 April 2014, "
        f"{c['through_cutoff_recidivists']:,} carry `two_year_recid=1` (y0). "
        f"All {c['later']:,} later screenings carry that label. "
        "[Barenstein (2019)](https://arxiv.org/pdf/1906.04711) attributes this pattern to different follow-up "
        "selection for people with and without recorded recidivism.", "",
        "The eight historical predictors include age and its category. Every recorded age matches completed "
        "years on 19 April 2016, one to four years above age at screening. The extraction date is unknown. "
        f"Using age at screening would change {c['changed_age_categories']:,} age categories. "
        f"Both incident dates are absent for {c['missing_both_incident_dates']} rows, leaving charge timing "
        f"uncertain. For {c['recidivists_over_730_days']} recorded recidivists the recorded reoffence date "
        "lies more than 730 days after screening. Identifiers, assessment scores and outcome fields were "
        "excluded from the predictors.", "",
        f"[D21](compas-d21.md) kept {retained} test rows per split through the cutoff. The same fitted models, "
        "historical age fields, training and validation rows, postprocessors and guard decisions were used. "
        "Both evaluations describe retrospective benchmark performance. Neither estimates performance at "
        "screening or the effect of training on an earlier cohort.", "",
        "## Verification", "",
        "The [source audit and COMPAS erratum](../../docs/phase0/dataset_verification.md), "
        "[dataset specifications](../../research/configs/datasets/README.md) and "
        "[independent review](../../docs/phase2/independent_data_review_protocol-v1.json) define the inputs. "
        "The split export gives counts before resampling. Its D21 columns apply only to COMPAS test rows. "
        "Individual records and row IDs remain local.", "",
        "Run `python -B -m scripts.experiment_t1` in the reference environment to recheck the source files, "
        "the two signed audit files and the 40 campaign manifests. To render the tables from the linked "
        "aggregate evidence alone, add `--from-report` followed by the JSON path.", ""])


def render(report, filename):
    _validate(report)
    cohorts = report["datasets"]
    return {**_exports(cohorts), "experiment-t1.md": _overview(cohorts, filename)}
