"""Reconcile the signed source and split audits with the rows used in Table T1."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pandas as pd

from research.data import (DATASET_IDS, load_dataset, load_spec, read_raw, read_source_file,
                           sha256_file)
from research.splits import PARTITIONS, SPLIT_SEEDS
from scripts import d21_cohort
from scripts.record_data_review import validate_audits
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


CELLS = ("a0_y0", "a0_y1", "a1_y0", "a1_y1")
SPLITS = ROOT / "data/prepared/foundation-smoke/splits"
REFERENCE_DATE = "2016-04-19"


def registration():
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    ref = ledger["evidence"]["independent_data_review"]
    review = json.loads((FROZEN.parent / ref["path"]).read_bytes())
    keys = ("manifest_id", "manifest_sha256", "registry_sha256", "environment_id", "code_and_config_sha256")
    if any(review[k] != reg[k] for k in keys):
        raise ValueError("T1 review and analysis registrations differ")
    sources = dict(reg["code_and_config_sha256"])
    for path, digest in sources.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f"T1 registered input changed: {path}")
    for module in ("experiment_t1", "t1_inputs", "t1_tables", "d21_cohort", "record_data_review",
                   "review_split_inputs", "verify_analysis_snapshot", "reproduce"):
        path = f"scripts/{module}.py"
        sources[path] = sha256_file(ROOT / path)
    gates = (json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    return {"table": "T1", "report_version": 1, "analysis_version": reg["plan"]["version"],
            "analysis_snapshot": reg["snapshot"], "gates_sha256": sha256(gates).hexdigest(),
            "review_sha256": ref["sha256"], "data_audit_sha256": review["data_audit_sha256"],
            "split_audit_sha256": review["split_audit_sha256"], "report_code_sha256": sources,
            **{k: reg[k] for k in keys if k != "code_and_config_sha256"}}, review


def _ages(birth, when):
    before_birthday = (when.dt.month * 100 + when.dt.day) < (birth.dt.month * 100 + birth.dt.day)
    return when.dt.year - birth.dt.year - before_birthday.astype(int)


def _bands(ages):
    # The source calls its upper band "Greater than 45" but includes age 45.
    return np.select([ages < 25, ages < 45], ["Less than 25", "25 - 45"], default="Greater than 45")


def _timing(raw, keep):
    birth = pd.to_datetime(raw["dob"], format="%Y-%m-%d")
    screening = pd.to_datetime(raw[d21_cohort.DATE], format="%Y-%m-%d")
    recorded = raw["age"].astype(int)
    at_screening = _ages(birth, screening)
    reference = pd.Series(pd.Timestamp(REFERENCE_DATE), index=raw.index)
    if (not recorded.eq(_ages(birth, reference)).all()
            or not np.array_equal(raw["age_cat"], _bands(recorded))
            or not recorded.gt(at_screening).all()):
        raise ValueError("COMPAS recorded age or age band differs from the source erratum")
    recid = raw["two_year_recid"].eq("1")
    if (raw.loc[~recid, d21_cohort.DATE].max() != d21_cohort.CUTOFF
            or not recid[~keep].all() or not (~keep).any()):
        raise ValueError("COMPAS D21 cutoff or later outcomes differ")
    offense = pd.to_datetime(raw["r_offense_date"].replace("", pd.NaT), format="%Y-%m-%d")
    return {"age_reference_date": REFERENCE_DATE, "age_excess_years": dict(Counter(recorded - at_screening)),
            "changed_age_categories": int((raw["age_cat"] != _bands(at_screening)).sum()),
            "missing_both_incident_dates": int((raw["c_offense_date"].eq("") & raw["c_arrest_date"].eq("")).sum()),
            "recidivists_over_730_days": int((recid & ((offense - screening).dt.days > 730)).sum()),
            "cutoff_inclusive": d21_cohort.CUTOFF, "through_cutoff": int(keep.sum()),
            "through_cutoff_recidivists": int(recid[keep].sum()), "later": int((~keep).sum()),
            "later_recidivists": int(recid[~keep].sum())}


def _taiwan(raw, target):
    non_id = raw.drop(columns="ID")
    groups = non_id.groupby(list(non_id.columns), sort=False).indices
    pairs = [indices for indices in groups.values() if len(indices) > 1]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("Taiwan coincident records no longer form pairs")
    predictors = non_id.drop(columns=target)
    outcomes = non_id.groupby(list(predictors.columns), sort=False)[target]
    unusual = {"EDUCATION": ("0", "5", "6"), "MARRIAGE": ("0",),
               **{f"PAY_{i}": ("-2", "0") for i in (0, 2, 3, 4, 5, 6)}}
    return {"unusual_codes": {k: {v: int(raw[k].eq(v).sum()) for v in vals} for k, vals in unusual.items()},
            "identical_non_id_pairs": len(pairs),
            "matching_predictors_and_sex": int((outcomes.size() > 1).sum()),
            "matching_with_different_outcomes": int((outcomes.nunique() > 1).sum())}, pairs


def _details(data, spec):
    ds = data.dataset_id
    meta = data.metadata
    mask, pairs = None, []
    details = {}
    if ds in ("adult", "compas"):
        details["race_counts"] = dict(Counter(meta["original_groups"]))
    if ds == "adult":
        sizes = Counter(Counter(data.entity_ids).values())
        details.update(block_sizes=dict(sizes), repeated_blocks=sum(n for k, n in sizes.items() if k > 1),
                       repeated_rows=sum(k*n for k, n in sizes.items() if k > 1))
    elif ds == "compas":
        raw = read_raw(spec)
        source = pd.read_csv(read_source_file(spec, d21_cohort.SOURCE, ROOT), dtype=str,
                             keep_default_na=False, usecols=["id", d21_cohort.DATE, "race", "two_year_recid"])
        mask = d21_cohort._source_mask(data, raw, source)
        details.update(_timing(raw, mask))
    elif ds == "german":
        ages = np.asarray(meta["source_ages"])
        changed = ages == 25
        if (not np.array_equal(data.groups, ages > 25)
                or not np.array_equal(np.asarray(meta["original_groups"]) == "1", ages >= 25)):
            raise ValueError("German controlled and historical age conventions differ from D19")
        details.update(meta["german_alignment"], favorable_at_25=int(data.labels[changed].sum()))
    elif ds == "taiwan":
        details, pairs = _taiwan(read_raw(spec), meta["target_column"])
    return details, mask, pairs


def _partition(data, indices, reviewed, mask):
    labels, groups = data.labels[indices], data.groups[indices]
    cells = d21_cohort._counts(labels, groups)["group_label_counts"]
    expected = {f"a{a}_y{y}": reviewed["group_label_counts"][f"group_{a}_label_{y}"]
                for a in (0, 1) for y in (0, 1)}
    sizes = Counter(data.entity_ids[indices])
    if (len(indices) != reviewed["row_count"] or len(sizes) != reviewed["entity_count"]
            or cells != expected or not all(cells.values())):
        raise ValueError("Partition support or identity counts differ from the reviewed rows")
    part = {"rows": len(indices), "entities": len(sizes), "group_label_counts": cells,
            "repeated_blocks": sum(k > 1 for k in sizes.values()),
            "rows_in_repeated_blocks": sum(k for k in sizes.values() if k > 1)}
    if mask is not None:
        selected = mask[indices]
        part["d21"] = d21_cohort._counts(labels[selected], groups[selected])
    return part


def _splits(data, splits, mask, pairs):
    ds = data.dataset_id
    lookup = {key: i for i, key in enumerate(data.sample_ids)}
    tests, results = [], []
    for seed, reviewed in zip(SPLIT_SEEDS, splits, strict=True):
        split_id = f"s{seed - 2000}"
        content = (SPLITS / ds / f"{split_id}.json").read_bytes()
        if reviewed["split_seed"] != seed or sha256(content).hexdigest() != reviewed["split_file_sha256"]:
            raise ValueError(f"{ds} {split_id}: split changed after review")
        split = json.loads(content)
        parts = {}
        membership = np.full(len(lookup), -1)
        for p, name in enumerate(PARTITIONS):
            ix = np.array([lookup[s] for s in split["partitions"][name]["sample_ids"]])
            membership[ix] = p
            parts[name] = _partition(data, ix, reviewed["partitions"][name], mask if name == "test" else None)
            if name == "test":
                tests.append(set(ix))
        if ((membership < 0).any() or sum(p["rows"] for p in parts.values()) != len(lookup)
                or sum(p["entities"] for p in parts.values()) != len(set(data.entity_ids))):
            raise ValueError(f"{ds} {split_id}: incomplete coverage or entity crossover")
        result = {k: reviewed[k] for k in ("split_seed", "split_manifest_id", "split_file_sha256", "method",
                                          "entity_blocking_used")}
        result.update(split_id=split_id, partitions=parts)
        if ds == "taiwan":
            result["coincident_pairs_across_partitions"] = sum(int(membership[i] != membership[j]) for i, j in pairs)
        results.append(result)
    overlaps = [len(a & b) for a, b in combinations(tests, 2)]
    return results, {"split_pairs": len(overlaps), "min_rows": min(overlaps), "max_rows": max(overlaps)}


def _cohort(ds, audited, splits):
    data, spec = load_dataset(ds), load_spec(ds)
    dropped = len(audited["dropped_missing_label_or_group"])
    if (dropped or audited["source_rows"] != audited["retained_rows"] + dropped
            or audited["retained_rows"] != len(data.labels)):
        raise ValueError(f"{ds}: cohort flow differs from the reviewed full cohort")
    if ds != "adult" and len(set(data.entity_ids)) != len(data.labels):
        raise ValueError(f"{ds}: expected unique identities")
    details, mask, pairs = _details(data, spec)
    results, overlap = _splits(data, splits, mask, pairs)
    # Explicit allowlist. Sample IDs, entity IDs, original values and the worksheet stay local.
    keys = ("source_rows", "retained_rows", "source_page", "raw_sha256", "source_sha256", "spec_sha256",
            "feature_count_without_protected", "missing_predictor_counts", "entity_policy", "group_label_counts",
            "target_column", "favorable_meaning", "reference_meaning")
    return {**{k: audited[k] for k in keys}, "excluded_missing_label_or_group": dropped,
            "favorable_local_value": spec["target"]["favorable_values"][0],
            "entities": len(set(data.entity_ids)), "favorable_rows": int(data.labels.sum()),
            "reference_rows": int(data.groups.sum()), "missing_predictor_rows": int(data.frame.isna().any(axis=1).sum()),
            "details": details, "splits": results, "test_overlap": overlap}


def build():
    reg, review = registration()
    data = (ROOT / review["data_audit"]["path"]).read_bytes()
    splits = (ROOT / review["split_audit"]["path"]).read_bytes()
    # Reconstruct the historical CSVs in memory and check each live manifest against the
    # prepared data and frozen campaign. Both regenerated audits must match the signed ones.
    validate_audits(review, data, splits, reg, reg["manifest_sha256"], ROOT)
    datasets = {row["dataset_id"]: row for row in json.loads(data)["datasets"]}
    checked = json.loads(splits)
    print("Verified source reconstruction and signed audits for 40 splits.", flush=True)
    cohorts = {ds: _cohort(ds, datasets[ds], checked["datasets"][ds]) for ds in DATASET_IDS}
    if reg != registration()[0]:
        raise ValueError("T1 inputs changed during analysis")
    return {**reg, "split_manifests_checked": checked["split_manifests_checked"],
            "partitions_checked": checked["partitions_checked"], "datasets": cohorts}
