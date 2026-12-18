"""Reconstruct historical split support and Adult D18 row budgets without fitting.

The caller verifies the preservation ZIP and the tagged source. This module
checks the ZIP member inventory, original cache and data before reconstruction.
Row fingerprints hash zero-based data-row ordinals in little-endian int64 order.
"""
import hashlib
import io
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# These are the actual cache selections, including the legacy adverse target
# polarity on COMPAS, German and Taiwan. German uses the saved age_binary.
SOURCES = {
    "adult": ("adult_full_dataset.csv", "income", "race", "White"),
    "compas": ("compas_recidivism_dataset.csv", "two_year_recid", "race", "Caucasian"),
    "german": ("german_credit.csv", "credit_risk", "age_binary", "1"),
    "taiwan": ("default of credit card clients.csv", "default payment next month", "SEX", "1"),
}
SEEDS = (42, 43, 44, 45, 46)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _member(archive, inventory, name):
    entry = inventory[name]
    payload = archive.read(name)
    _require(len(payload) == entry["bytes"] and hashlib.sha256(payload).hexdigest() == entry["sha256"],
             f"Archived member differs from inventory: {name}")
    return payload


def _counts(values):
    counts = np.bincount(values, minlength=2)
    return {str(i): int(counts[i]) for i in (0, 1)}


def _row_digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def _historical_vectors(data, dataset):
    _, target, protected, privileged = SOURCES[dataset]
    # Reading just these two columns preserves CSV row order. Historical
    # categorical-predictor encoding never entered either split stratifier.
    frame = pd.read_csv(io.BytesIO(data), usecols=[target, protected], skipinitialspace=True,
                        na_values=["?", " ?", "? ", "NA", "N/A", ""])
    for column in (target, protected):
        series = frame[column]
        if pd.api.types.is_string_dtype(series.dtype):
            series = series.str.strip().replace("?", pd.NA)
        if series.isna().any():
            mode = series.mode()
            series = series.fillna(mode.iloc[0] if len(mode) else 0)
        frame[column] = series
    target_strings = frame[target].astype(str).str.strip()
    if dataset == "adult":
        _require(set(target_strings.unique()) == {"<=50K", ">50K"}, "Unexpected archived Adult income labels")
        y = (target_strings == ">50K").to_numpy(dtype=np.int8)
    else:
        numeric = pd.to_numeric(target_strings, errors="raise")
        _require(set(numeric.unique()) == {0, 1}, f"Expected archived 0/1 target for {dataset}")
        y = numeric.to_numpy(dtype=np.int8)
    # All four cache choices reach the first successful tagged equality
    # branch. Refuse a dataset that would require one of the fallback rules.
    a = (frame[protected].astype(str).str.strip() == privileged).to_numpy(dtype=np.int8)
    _require(set(np.unique(a)) == {0, 1}, f"Historical privileged-value equality failed for {dataset}")
    return y, a


def _d18(train, y):
    # PCG64 specifies an accounting realization of the proposed D18 operation.
    # Its final shuffle continues the same stream after the replacement draws.
    train = np.sort(train)
    counts = np.bincount(y[train], minlength=2)
    _require(0 < counts.min() < counts.max(), "D18 needs two unequally represented classes")
    minority = int(np.argmin(counts))
    extra = int(counts.max() - counts.min())
    rng = np.random.Generator(np.random.PCG64(6000))
    minority_rows = train[y[train] == minority]
    draws = rng.choice(minority_rows, size=extra, replace=True)
    shuffled = rng.permutation(np.concatenate((train, draws)))
    multiplicities = np.bincount(shuffled, minlength=len(y))[train]
    final_counts = _counts(y[shuffled])
    _require(np.all(multiplicities >= 1) and final_counts["0"] == final_counts["1"] == counts.max(),
             "D18 draw did not preserve all original rows and balance the labels")
    return {"original_training_rows": len(train), "minority_label": minority, "replacement_draws": extra,
            "minority_candidate_rows": len(minority_rows), "draw_probability_per_minority_row": 1 / len(minority_rows),
            "balanced_training_rows": len(shuffled), "balanced_label_counts": final_counts,
            "sampler_seed": 6000, "sampler_realization": "NumPy PCG64; sorted CSV row ordinals, choice then permutation",
            "sorted_training_rows_sha256": _row_digest(train), "minority_draw_order_sha256": _row_digest(draws),
            "training_multiplicities_sha256": _row_digest(multiplicities),
            "shuffled_training_rows_sha256": _row_digest(shuffled)}


def historical_partitions(archive):
    """Return one partition record per legacy dataset and seed from an open ZipFile."""
    manifest = json.loads(archive.read("MANIFEST.json"))
    inventory = {entry["path"]: entry for entry in manifest["files"]}
    _require(manifest["schema_version"] == 1 and len(inventory) == len(manifest["files"])
             and len(archive.namelist()) == len(set(archive.namelist())), "Ambiguous archive inventory")
    raw = "working-copy/data/raw/"
    checksums = {}
    for line in _member(archive, inventory, raw + "SHA256SUMS.txt").decode().splitlines():
        digest, filename = line.split(" *", 1)
        checksums[filename] = digest
    expected_files = {fields[0] for fields in SOURCES.values()}
    _require(set(checksums) == expected_files, "Unexpected archival raw dataset inventory")
    results = {}
    for path in sorted(inventory):
        if not (path.startswith("working-copy/backend/cache/") and path.endswith("/results.json")):
            continue
        session = json.loads(_member(archive, inventory, path))
        metadata = json.loads(_member(archive, inventory, path.rsplit("/", 1)[0] + "/meta.json"))
        config = session["config"]
        dataset = next((d for d, fields in SOURCES.items() if fields[1] == config["target_column"]), None)
        _require(dataset is not None and dataset not in results, "Unknown or duplicate legacy session")
        filename, target, protected, privileged = SOURCES[dataset]
        _require(config["protected_attribute"] == metadata["protected"] == protected
                 and metadata["target"] == target and config["privileged_value"] == privileged
                 and config["protected_threshold"] is None and config["favorable_value"] is None
                 and config["test_size"] == .3 and config["n_seeds"] == session["n_seeds"] == len(SEEDS)
                 and session["seeds"] == list(SEEDS), f"Different historical split configuration for {dataset}")
        data = _member(archive, inventory, raw + filename)
        _require(hashlib.sha256(data).hexdigest() == checksums[filename], "Historical raw data hash differs")
        y, a = _historical_vectors(data, dataset)
        baseline = session["baseline"]
        group_sizes = {name: {"total": int((a == group).sum()), "positive": int(y[a == group].sum())}
                       for group, name in enumerate(("unprivileged", "privileged"))}
        _require(len(y) == metadata["dataset_rows"] == baseline["total_rows"]
                 and _counts(y) == baseline["class_distribution"] and group_sizes == baseline["group_sizes"],
                 f"Historical label/group mapping differs from the cached baseline for {dataset}")
        ordinals = np.arange(len(y), dtype=np.int64)
        records = []
        for seed in SEEDS:
            train_val, test = train_test_split(ordinals, test_size=.3, random_state=seed, stratify=y)
            train, val = train_test_split(train_val, test_size=.1 / (1 - .3), random_state=seed,
                                          stratify=y[train_val])
            sizes = {"train": len(train), "validation": len(val), "test": len(test)}
            _require(list(sizes.values()) == [baseline["train_size"], baseline["val_size"], baseline["test_size"]],
                     "Split sizes differ from the archived session")
            val_counts = _counts(a[val])
            record = {"legacy_seed": seed, "validation_group_counts": val_counts,
                      "minimum_validation_group": min(val_counts.values()), "train_label_counts": _counts(y[train]),
                      "partition_rows": sizes, "partition_ordinals_sha256": {
                          "train": _row_digest(train), "validation": _row_digest(val), "test": _row_digest(test)}}
            if dataset == "adult":
                record["d18"] = _d18(train, y)
            records.append(record)
        results[dataset] = records
    _require(set(results) == set(SOURCES), "Missing historical cache session")
    return results
