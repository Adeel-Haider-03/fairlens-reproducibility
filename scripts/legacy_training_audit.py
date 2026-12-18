"""Verify the Track L training-only transforms independently of the fitting adapter."""
from collections import Counter
import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash, capture_provenance
from scripts.legacy_partition_accounting import _row_digest
from scripts.legacy_pilot_audit import PARTITIONS, _array_hash, _counts, _require, audit_outputs
from scripts.legacy_rung_protocol import partition_record, resolve_rung
from scripts.run_measured_pilot import ROOT, sha


RUNG = "training_only_preprocessing"


def _category(value):
    if pd.isna(value):
        return None
    if isinstance(value, (float, np.floating)):
        _require(np.isfinite(value), "Nonfinite categorical code")
        if value.is_integer():
            return str(int(value))
    return str(value)


def _reconstruct(frame, splits, group, names, spec):
    """Fit medians, deterministic modes and sorted category codes using original train ordinals."""
    train = splits["train"]
    predictors = names[:-1]
    num, cat = spec["numeric_features"], spec["categorical_features"]
    _require(list(frame.columns) == predictors == spec["feature_columns"] and frame.columns.is_unique
             and frame.index.dtype.kind in "iu" and np.array_equal(frame.index, np.arange(len(frame)))
             and not set(predictors).intersection(spec["protected_source_columns"]) and len(set(names)) == len(names)
             and len(set(num + cat)) == len(predictors) == len(num + cat)
             and set(frame.columns) == set(predictors) == set(num + cat), "Different predictor schema")
    encoded, medians, modes, vocab = {}, {}, {}, {}
    for name in num:
        values = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        _require(not np.isinf(values).any(), f"Nonfinite numeric predictor {name}")
        observed = values[train][~np.isnan(values[train])]
        _require(len(observed) > 0, f"No training observations for {name}")
        medians[name] = float(np.median(observed))
        encoded[name] = np.where(np.isnan(values), medians[name], values)
    for name in cat:
        values = [_category(v) for v in frame[name].array]
        counts = Counter(values[i] for i in train if values[i] is not None)
        _require(bool(counts), f"No training observations for {name}")
        highest_count = max(counts.values())
        modes[name] = min(k for k, n in counts.items() if n == highest_count)
        categories = sorted(counts)
        vocab[name] = categories
        lookup = {c: i for i, c in enumerate(categories)}
        encoded[name] = np.array([lookup.get(modes[name] if c is None else c, -1) for c in values])

    raw = {p: np.asfortranarray(np.column_stack([*(encoded[k][rows] for k in predictors), group[rows]]),
                                dtype=np.float64) for p, rows in splits.items()}
    # Keep the reference kernel and column layout for byte-exact fitted moments
    # and signed matrix digests, especially on nearly constant columns.
    scaler = StandardScaler().fit(raw["train"])
    scaled = {p: scaler.transform(x) for p, x in raw.items()}
    diagnostics = {
        p: {"missing_counts": {k: int(frame[k].isna().to_numpy()[rows].sum()) for k in predictors},
            "unknown_category_counts": {k: int((encoded[k][rows] == -1).sum()) for k in cat}}
        for p, rows in splits.items()
    }
    state = {"numeric_medians": medians, "categorical_modes": modes, "ordinal_categories": vocab,
             "unknown_value": -1, "feature_names": names, "numeric_features": num, "categorical_features": cat,
             "fit_partition": "train", "train_ordinals_sha256": _row_digest(train),
             "training_scaler": {"mean": scaler.mean_.tolist(), "var": scaler.var_.tolist(),
                                 "scale": scaler.scale_.tolist(), "n_samples_seen": int(scaler.n_samples_seen_)}}
    return state, diagnostics, raw, scaled


def _audit_transform(prep, favorable, canonical, spec, protocol, arrays, vectors, actual=None):
    dataset, seed, raw_hash = prep["dataset"], prep["legacy_seed"], spec["raw_sha256"]
    _require(dataset == spec["dataset_id"] == canonical.dataset_id and canonical.metadata["raw_sha256"] == raw_hash
             and prep["data_sha256"] == raw_hash, "Different raw dataset")
    _require(favorable["rung"] == "favorable_labels" and prep["rung"] == RUNG and
             prep["favorable_preparation_id"] == canonical_hash(favorable), "Different favorable preparation")
    replaced = {"full_data_imputation", "full_data_label_encoder_classes", "rung", "training_scaler_mean",
                "training_scaler_scale"}
    _require(all(prep.get(k) == v for k, v in favorable.items() if k not in replaced)
             and "full_data_imputation" not in prep and "full_data_label_encoder_classes" not in prep,
             "Historical or favorable settings changed outside training-only preprocessing")
    _require(favorable["target_mapping"] == spec["target"] and favorable["source_reconstructed_sha256"] == raw_hash
             and favorable["source_sha256"] == canonical.metadata["source_sha256"] ==
             {s["file"]: s["sha256"] for s in spec["source_files"]}, "Different favorable source mapping")
    n = spec["expected_rows"]
    _require(np.array_equal(canonical.sample_ids, [f"{dataset}:{raw_hash[:12]}:{i:06d}" for i in range(n)])
             and len(canonical.frame) == n, "Canonical frame does not follow the archived row order")
    y, original = np.asarray(canonical.labels), np.asarray(canonical.metadata["original_labels"])
    ly, group = map(np.asarray, vectors)
    for v in (ly, group, y):
        _require(v.shape == (n,) and v.dtype.kind in "biuf" and np.isin(v, [0, 1]).all(), "Invalid source vectors")
    _require(original.dtype.kind == "U" and original.shape == (n,) and
             np.isin(original, spec["target"]["allowed_values"]).all() and
             np.array_equal(np.isin(original, spec["target"]["favorable_values"]), y) and
             np.array_equal(y, ly if dataset == "adult" else 1 - ly), "Favorable source target differs")
    if dataset != "german":
        _require(np.array_equal(group, canonical.groups), "Unexpected protected-group change")
    splits = {p: np.asarray(arrays[f"{p}_ordinals"]) for p in PARTITIONS}
    bindings = protocol["bindings"][f"{dataset}/{seed}"]
    _require(protocol["report_id"] == canonical_hash({k: v for k, v in protocol.items() if k != "report_id"}),
             "Rung protocol checksum differs")
    for rung, target in (("historical", ly), ("favorable_labels", y), (RUNG, y)):
        rec = partition_record(raw_hash, splits, target, group)
        pid = rec["partition_id"]
        _require(bindings[rung] == {"split_seed": seed, "split_manifest_id": None, "partition_id": pid}
                 and protocol["partitions"].get(pid) == rec and
                 pid == prep["historical_partition_id" if rung == "historical" else "partition_id"],
                 f"{rung} inputs differ from the bound partition")
    for p, rows in splits.items():
        for field, source in (("legacy_y", ly), ("source_label", original), ("a", group), ("y", y)):
            values = np.asarray(arrays[f"{p}_{field}"])
            _require(values.dtype.kind in ("U" if field == "source_label" else "biuf")
                     and np.array_equal(values, source[rows]),
                     f"{p}_{field} differs from its source rows")

    names, protected = prep["feature_names"], prep["protected_attribute"]
    _require(names[-1] == protected and prep["adb_feature_names"] == [*(f"x{i}" for i in range(len(names))), protected],
             "Different ordinary or duplicated ADB protected feature")
    state, diagnostics, raw, scaled = _reconstruct(canonical.frame, splits, group, names, spec)
    _require(prep["fit_state"] == state and prep["fit_state_id"] == canonical_hash(state),
             "Fitted training state differs from independent replay")
    _require(prep["partition_diagnostics"] == diagnostics, "Unknown-category or missing-value counts differ")
    scaler = state["training_scaler"]
    _require(prep["training_scaler_mean"] == scaler["mean"] and prep["training_scaler_scale"] == scaler["scale"],
             "ADB scaler differs from reconstructed training moments")
    hashes = {p: {"x": _array_hash(raw[p]), "scaled": _array_hash(scaled[p])} for p in PARTITIONS}
    _require(prep["matrix_sha256"] == hashes, "Transformed matrix hashes differ from independent replay")
    for p in PARTITIONS:
        _require(prep["matrix_shapes"][p] == list(raw[p].shape), f"{p} shape differs")
        if actual is not None:
            _require(_array_hash(actual[p].x) == hashes[p]["x"] and _array_hash(actual[p].scaled) == hashes[p]["scaled"],
                     f"Prepared {p} model or ADB matrix differs from recorded matrices")
    return {"rung": RUNG, "partition_id": prep["partition_id"], "fit_state_id": prep["fit_state_id"],
            "matrix_sha256": hashes, "partition_diagnostics": diagnostics}


def audit_training_preparation(prepared, favorable_prepared, canonical_data, spec, rung_protocol):
    """Verify all in-memory transformed arrays against canonical predictors and earlier rung."""
    n = spec["expected_rows"]
    groups, legacy = np.empty(n, dtype=int), np.empty(n, dtype=int)
    _require(prepared.adb_script == favorable_prepared.adb_script and
             hashlib.sha256(prepared.adb_script).hexdigest() == prepared.metadata["adb_subprocess_sha256"],
             "Archived ADB worker differs from the preceding rung")
    arrays = {}
    prior_splits = [np.asarray(favorable_prepared.parts[p].rows) for p in PARTITIONS]
    _require(all(r.ndim == 1 and r.dtype.kind in "iu" for r in prior_splits) and
             np.array_equal(np.sort(np.concatenate(prior_splits)), np.arange(n)), "Invalid favorable partitions")
    for p in PARTITIONS:
        rows, current = favorable_prepared.parts[p].rows, prepared.parts[p]
        for vector in (favorable_prepared.parts[p].a, favorable_prepared.legacy_labels[p]):
            _require(np.shape(vector) == rows.shape and np.asarray(vector).dtype.kind in "biuf" and
                     np.isin(vector, [0, 1]).all(), "Invalid favorable group or archived target vector")
        _require(np.array_equal(current.rows, rows) and np.array_equal(current.y, favorable_prepared.parts[p].y)
                 and np.array_equal(prepared.source_labels[p], favorable_prepared.source_labels[p]),
                 f"Different {p} rows or outcomes from the favorable rung")
        groups[rows] = favorable_prepared.parts[p].a
        legacy[rows] = favorable_prepared.legacy_labels[p]
        arrays.update({f"{p}_ordinals": current.rows, f"{p}_y": current.y, f"{p}_a": current.a,
                       f"{p}_legacy_y": prepared.legacy_labels[p], f"{p}_source_label": prepared.source_labels[p]})
    return _audit_transform(prepared.metadata, favorable_prepared.metadata, canonical_data, spec, rung_protocol,
                            arrays, (legacy, groups), prepared.parts)


def audit_training_outputs(metadata, arrays, accounting_partition, rung_protocol, *, legacy_vectors,
                           canonical_data, spec, spec_sha256, protocol_sha256, favorable_preparation):
    """Reconstruct preprocessing and recompute saved model metrics/guard selection privately."""
    from scripts.legacy_training_preprocessing import ADAPTER_SOURCES

    prep = metadata["preparation"]
    recipe = resolve_rung(metadata["dataset"], metadata["family"], metadata["legacy_seed"], RUNG)
    _require(metadata["rung"] == metadata["branch"] == RUNG and metadata["seed_roles"] == recipe and
             prep["dataset"] == metadata["dataset"] and prep["legacy_seed"] == metadata["legacy_seed"],
             "Unexpected training rung identity or RNG settings")
    _require(prep["spec_sha256"] == spec_sha256 and prep["rung_protocol_sha256"] == protocol_sha256,
             "Dataset specification or protocol file differs")
    sources = {p: sha(ROOT / p) for p in ADAPTER_SOURCES}
    implementation = canonical_hash({"rung": RUNG, "sources": sources, "reference": capture_provenance(),
                                     "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")})
    _require(metadata["source_files_sha256"] == sources and metadata["implementation_id"] == implementation,
             "Training rung implementation differs")
    audit = _audit_transform(prep, favorable_preparation, canonical_data, spec, rung_protocol, arrays, legacy_vectors)
    stages = metadata["stages"]
    for name in ("baseline", "reweighing", "adb", "historical_guard"):
        _require(stages[name]["identity"]["rung"] == RUNG, f"Different {name} run identity")
    _require(stages["reweighing"]["identity"]["training_seed"] == recipe["training_seed"] and
             stages["adb"]["identity"]["training_seed"] == recipe["adb_training_seed"], "Different model seeds")
    train = np.asarray(arrays["train_ordinals"])
    _require(_counts(np.asarray(legacy_vectors[0])[train]) == accounting_partition["train_label_counts"],
             "Archived legacy label counts differ")
    # Only the structural seven-stage contract is historical. Keep the actual
    # stage identities, their signed preparation and their outputs for replay.
    auxiliary = {f"{p}_{field}" for p in PARTITIONS for field in ("source_label", "legacy_y")}
    common_arrays = {k: arrays[k] for k in arrays if k not in auxiliary}
    account = {**accounting_partition, "train_label_counts": _counts(canonical_data.labels[train])}
    metrics, status = audit_outputs({**metadata, "branch": "historical"}, common_arrays, account, "historical",
                                   source_vectors=(canonical_data.labels, legacy_vectors[1]))
    return metrics, {**status, **audit}
