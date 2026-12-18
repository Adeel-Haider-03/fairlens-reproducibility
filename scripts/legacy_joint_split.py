"""Prepare Track L's reviewed joint splits with training-only ordinal inputs."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash
from research.data import load_dataset, load_spec
from research.preprocessing import fit_preprocessor
from research.splits import split_indices
from scripts import legacy_compatibility as legacy
from scripts import legacy_favorable_labels as favorable
from scripts import legacy_german_group as german
from scripts import legacy_separated_rng as rng
from scripts.legacy_accounting import MANIFEST, MANIFEST_HASH
from scripts.legacy_partition_accounting import _row_digest
from scripts.legacy_rung_protocol import partition_record, resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha


RUNG = "joint_60_20_20_split"
ADAPTER_SOURCES = (*german.ADAPTER_SOURCES, "research/splits.py", "scripts/legacy_joint_split.py",
                   "scripts/legacy_joint_split_pipeline.py")


@dataclass
class PreparedJointSplit(rng.single.PreparedSingle):
    """Bind new ordered rows, train-fitted transforms and the single raw ADB group feature."""


def _source_targets(previous, data, spec):
    """Authenticate source ordinals and recover both archived target vectors in source order."""
    old = previous.metadata
    ds, raw_hash = old["dataset"], old["data_sha256"]
    n = len(data.frame)
    expected_ids = [f"{ds}:{raw_hash[:12]}:{i:06d}" for i in range(n)]
    if (data.dataset_id != ds or spec["dataset_id"] != ds
            or not (raw_hash == data.metadata["raw_sha256"] == spec["raw_sha256"])
            or data.metadata["source_sha256"] != old["source_sha256"]
            or data.metadata["spec_sha256"] != hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            or n != sum(len(p.rows) for p in previous.parts.values())
            or not np.array_equal(data.sample_ids, expected_ids) or data.frame.index.dtype.kind not in "iu"
            or not np.array_equal(data.frame.index, np.arange(n))):
        raise ValueError("Joint split data or source ordinals differ from the verified predecessor")
    if (list(data.frame.columns) != spec["feature_columns"]
            or [*spec["feature_columns"], spec["protected"]["column"]] != old["feature_names"]
            or old["fit_state"]["numeric_features"] != spec["numeric_features"]
            or old["fit_state"]["categorical_features"] != spec["categorical_features"]
            or old["target_mapping"] != spec["target"]):
        raise ValueError("Joint split requires the original protected, target and ordinal predictor schema")
    if ds == "german":
        ages = np.asarray(data.metadata["source_ages"])
        if (ages.shape != (n,) or ages.dtype.kind not in "iu" or not np.array_equal(data.groups, ages > 25)
                or old["group_transition"]["source_ages_sha256"] != _row_digest(ages)):
            raise ValueError("German reference groups must still match the aligned source age > 25")
    source = np.asarray(data.metadata["original_labels"], dtype=str)
    if not np.array_equal(np.isin(source, spec["target"]["favorable_values"]), data.labels):
        raise ValueError("Favorable outcomes differ from the source target values")
    archival = data.labels if ds == "adult" else 1 - data.labels
    # Preserve the predecessor vectors' stored types as well as their values.
    legacy_y = np.empty(n, dtype=np.result_type(*[v.dtype for v in previous.legacy_labels.values()]))
    source_y = np.empty(n, dtype=np.result_type(*[v.dtype for v in previous.source_labels.values()]))
    for name, part in previous.parts.items():
        ix = part.rows
        if (not np.array_equal(part.y, data.labels[ix]) or not np.array_equal(part.a, data.groups[ix])
                or not np.array_equal(previous.legacy_labels[name], archival[ix])
                or not np.array_equal(previous.source_labels[name], source[ix])):
            raise ValueError(f"{name}: predecessor groups or targets differ on the original rows")
        legacy_y[ix], source_y[ix] = previous.legacy_labels[name], previous.source_labels[name]
    return legacy_y, source_y


def _fit_partitions(previous, data, spec, indices):
    names = previous.metadata["feature_names"]
    numeric, categorical = spec["numeric_features"], spec["categorical_features"]
    frames = {p: data.frame.iloc[ix] for p, ix in indices.items()}
    groups = {p: data.groups[ix].astype(previous.parts[p].a.dtype) for p, ix in indices.items()}
    transformer = fit_preprocessor(frames["train"], groups["train"], numeric_features=numeric,
                                   categorical_features=categorical, protected_source_columns=spec["protected_source_columns"],
                                   encoding="ordinal", include_protected=True, scale_numeric=False)
    # Restore the archived feature order before fitting the column-major scaler.
    block_names = [*numeric, *categorical, names[-1]]
    order = [block_names.index(col) for col in names]
    matrices = {p: np.asfortranarray(transformer.transform(frame, groups[p])[:, order]) for p, frame in frames.items()}
    scaler = StandardScaler().fit(matrices["train"])
    parts = {p: legacy.Partition(ix, matrices[p], np.asfortranarray(scaler.transform(matrices[p])),
                                 data.labels[ix].astype(previous.parts[p].y.dtype), groups[p]) for p, ix in indices.items()}
    state = {"fit_partition": "train", "train_ordinals_sha256": _row_digest(indices["train"]),
             "feature_names": names, "numeric_features": numeric, "categorical_features": categorical,
             "numeric_medians": dict(zip(numeric, transformer.numeric_imputer.statistics_.tolist())) if numeric else {},
             "categorical_modes": dict(zip(categorical, transformer.categorical_imputer.statistics_.tolist())) if categorical else {},
             "ordinal_categories": dict(zip(categorical, (v.tolist() for v in transformer.encoder.categories_))) if categorical else {},
             "unknown_value": -1, "training_scaler": {"mean": scaler.mean_.tolist(), "var": scaler.var_.tolist(),
             "scale": scaler.scale_.tolist(), "n_samples_seen": int(scaler.n_samples_seen_)}}
    diagnostics = {p: {"missing_counts": {col: int(frame[col].isna().sum()) for col in spec["feature_columns"]},
                       "unknown_category_counts": {col: int((parts[p].x[:, names.index(col)] == -1).sum())
                                                   for col in categorical}} for p, frame in frames.items()}
    return parts, state, diagnostics


def apply_joint_split(previous, data, spec, manifest):
    """Apply a validated sample manifest using its exact order, without drawing new split assignments."""
    old = previous.metadata
    ds, seed = old["dataset"], old["legacy_seed"]
    prior_roles = resolve_rung(ds, "RF", seed, german.RUNG)
    expected_type = german.PreparedGermanGroup if ds == "german" else rng.PreparedSeparated
    if not isinstance(previous, expected_type) or old.get("rung") != prior_roles["rung"]:
        raise ValueError("Expected the German group predecessor or its separated-RNG alias")
    rng._checked_worker(previous)
    config = resolve_rung(ds, "RF", seed, RUNG)
    if (old["rng_seeds"] != {k: prior_roles[k] for k in rng.SEED_ROLES}
            or config["split_seed"] != manifest["split_seed"]):
        raise ValueError("Manifest split seed or predecessor RNG roles differ from the matched assignment")
    legacy_y, source_y = _source_targets(previous, data, spec)
    indices = split_indices(manifest, data)
    record = partition_record(old["data_sha256"], indices, data.labels, data.groups)
    # A production predecessor already carries the reviewed protocol digest.
    # Require the registered assignment even if a caller supplies a valid
    # but different manifest with a newly computed integrity hash.
    if old.get("rung_protocol_sha256") == favorable.RUNG_PROTOCOL_SHA256:
        protocol = _reviewed_protocol()
        bindings = protocol["bindings"][f"{ds}/{seed}"]
        prior = {"partition_id": old["partition_id"], "split_seed": seed, "split_manifest_id": None}
        current = {"partition_id": record["partition_id"], "split_seed": config["split_seed"],
                   "split_manifest_id": manifest["manifest_id"]}
        if (bindings[old["rung"]] != prior or bindings[RUNG] != current
                or protocol["partitions"].get(record["partition_id"]) != record):
            raise ValueError("Joint split differs from the reviewed predecessor or ordered manifest assignment")
    parts, state, diagnostics = _fit_partitions(previous, data, spec, indices)
    meta = {**old, "rung": RUNG, "previous_rung": old["rung"], "previous_preparation_id": previous.prepared_id,
            "previous_partition_id": old["partition_id"], "partition_id": record["partition_id"],
            "split_manifest_id": manifest["manifest_id"], "split_seed": config["split_seed"],
            "rng_seeds": {k: config[k] for k in rng.SEED_ROLES},
            "partition_ordinals_sha256": record["partition_ordinals_sha256"],
            "partition_rows": {p: len(part.rows) for p, part in parts.items()},
            "matrix_shapes": {p: list(part.x.shape) for p, part in parts.items()},
            "fit_state": state, "fit_state_id": canonical_hash(state), "partition_diagnostics": diagnostics,
            "training_scaler_mean": state["training_scaler"]["mean"], "training_scaler_scale": state["training_scaler"]["scale"],
            "matrix_sha256": {p: {"x": legacy._array_hash(part.x), "scaled": legacy._array_hash(part.scaled)}
                              for p, part in parts.items()}}
    # Inspect the tagged worker constructor on each newly fitted matrix.
    _, boundary = rng.single._worker_inputs(legacy.Prepared(parts, meta, previous.adb_script))
    meta.update(adb_boundary=boundary, adb_boundary_id=canonical_hash(boundary))
    return PreparedJointSplit(parts, meta, previous.adb_script, {p: legacy_y[ix] for p, ix in indices.items()},
                              {p: source_y[ix] for p, ix in indices.items()}, canonical_hash(meta))


def _bound_manifest(dataset, split_seed, binding):
    if sha(MANIFEST) != MANIFEST_HASH:
        raise ValueError("Campaign manifest differs from the reviewed binding")
    contexts = {(n["context"]["split_path"], n["context"]["split_file_sha256"], n["context"]["split_manifest_id"])
                for n in read(MANIFEST)["nodes"] if n["kind"] == "fit" and n["spec"]["dataset"] == dataset
                and n["spec"]["split_seed"] == split_seed}
    if len(contexts) != 1:
        raise ValueError("Missing or ambiguous reviewed split-file binding")
    path, digest, manifest_id = contexts.pop()
    if binding["split_manifest_id"] != manifest_id or binding["split_seed"] != split_seed or sha(ROOT / path) != digest:
        raise ValueError("Split file differs from the campaign or Track L protocol binding")
    manifest = read(ROOT / path)
    if manifest["manifest_id"] != manifest_id:
        raise ValueError("Split file contains a different manifest identity")
    return manifest


def _reviewed_protocol():
    if sha(favorable.RUNG_PROTOCOL) != favorable.RUNG_PROTOCOL_SHA256:
        raise ValueError("Track L rung protocol digest differs")
    return read(favorable.RUNG_PROTOCOL)


def prepare_joint_split(archive_path, dataset, legacy_seed):
    previous = german.prepare_german_group(archive_path, dataset, legacy_seed)
    protocol = _reviewed_protocol()
    binding = protocol["bindings"][f"{dataset}/{legacy_seed}"][RUNG]
    seed = resolve_rung(dataset, "RF", legacy_seed, RUNG)["split_seed"]
    manifest = _bound_manifest(dataset, seed, binding)
    prepared = apply_joint_split(previous, load_dataset(dataset), load_spec(dataset), manifest)
    if binding["partition_id"] != prepared.metadata["partition_id"]:
        raise ValueError("Joint split differs from the reviewed order, groups and favorable labels")
    return prepared


def run_joint_split(prepared, family):
    from scripts.legacy_joint_split_pipeline import run_joint_split as run
    return run(prepared, family)
