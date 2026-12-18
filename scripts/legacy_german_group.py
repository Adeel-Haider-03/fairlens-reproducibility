"""Track L's German Credit reference group on the separated-RNG rung's original rows."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from time import perf_counter

import numpy as np
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash, capture_provenance
from research.data import load_dataset
from scripts import legacy_compatibility as legacy
from scripts import legacy_favorable_labels as favorable
from scripts import legacy_separated_rng as rng
from scripts.legacy_partition_accounting import _row_digest
from scripts.legacy_rung_protocol import ceo_candidate_identity, partition_record, resolve_rung
from scripts.run_measured_pilot import ROOT, sha


RUNG = "german_group"
ADAPTER_SOURCES = (*rng.ADAPTER_SOURCES, "scripts/legacy_german_group.py", "scripts/legacy_german_group_audit.py")


@dataclass
class PreparedGermanGroup(rng.PreparedSeparated):
    """A German preparation with the aligned UCI age correction and its own partition identity."""


def _source_ages(parent, data):
    meta = parent.metadata
    n = sum(len(part.rows) for part in parent.parts.values())
    raw_hash = meta["data_sha256"]
    ids = [f"german:{raw_hash[:12]}:{i:06d}" for i in range(n)]
    if (data.dataset_id != "german" or data.metadata["raw_sha256"] != raw_hash
            or data.metadata["source_sha256"] != meta["source_sha256"]
            or not np.array_equal(data.sample_ids, ids)):
        raise ValueError("German source data or row identity differs from the separated preparation")
    ages = np.asarray(data.metadata["source_ages"])
    if ages.shape != (n,) or ages.dtype.kind not in "iu":
        raise ValueError("Expected an aligned integer source age for each original German row")
    old_groups = (ages >= 25).astype(int)
    source_labels = np.asarray(data.metadata["original_labels"], dtype=str)
    if (not np.array_equal(data.metadata["original_groups"], old_groups.astype(str))
            or not np.array_equal(data.groups, (ages > 25).astype(int))
            or not np.array_equal(source_labels, np.where(data.labels == 1, "0", "1"))):
        raise ValueError("German source groups or favorable labels differ from the reviewed rules")
    for name, part in parent.parts.items():
        rows = part.rows
        if (not np.array_equal(part.a, old_groups[rows]) or not np.array_equal(part.y, data.labels[rows])
                or not np.array_equal(parent.legacy_labels[name], 1 - part.y)
                or not np.array_equal(parent.source_labels[name], source_labels[rows])):
            raise ValueError(f"{name}: preceding rows, labels or age >= 25 groups differ from source")
    return ages


def apply_german_group(previous_separated, canonical_data=None):
    """Update the protected column using verified source ages. Other datasets reuse their task."""
    old = previous_separated
    if not isinstance(old, rng.PreparedSeparated) or old.metadata.get("rung") != rng.RUNG:
        raise ValueError("Expected the verified separated-RNG predecessor")
    rng._checked_worker(old)
    prev = old.metadata
    config = resolve_rung(prev["dataset"], "RF", prev["legacy_seed"], RUNG)
    if prev["rng_seeds"] != {key: config[key] for key in rng.SEED_ROLES}:
        raise ValueError("The separated training and prediction seeds must be preserved")
    if config["rung"] == rng.RUNG:
        return old

    data = load_dataset("german") if canonical_data is None else canonical_data
    ages = _source_ages(old, data)
    groups = (ages > 25).astype(int)
    indices = {p: part.rows for p, part in old.parts.items()}
    record = partition_record(prev["data_sha256"], indices, data.labels, groups)

    # Each StandardScaler column is fitted independently. Refit only the group
    # on the unchanged training rows; keep every other learned value and column.
    scaler = StandardScaler().fit(groups[indices["train"], None].astype(float))
    old_state = prev["fit_state"]
    scale_state = {**old_state["training_scaler"]}
    for key, value in (("mean", scaler.mean_[0]), ("var", scaler.var_[0]), ("scale", scaler.scale_[0])):
        scale_state[key] = [*scale_state[key][:-1], float(value)]
    state = {**old_state, "training_scaler": scale_state}
    parts, hashes = {}, {}
    for name, part in old.parts.items():
        group = groups[part.rows].astype(part.a.dtype)
        x, scaled = part.x.copy(order="K"), part.scaled.copy(order="K")
        x[:, -1] = group
        scaled[:, -1] = scaler.transform(group[:, None]).ravel()
        parts[name] = replace(part, x=x, scaled=scaled, a=group)
        hashes[name] = {"x": legacy._array_hash(x), "scaled": legacy._array_hash(scaled)}

    changed = np.flatnonzero(ages == 25)
    transition = {"previous_reference_rule": "age >= 25", "reference_rule": "age > 25",
                  "source_ages_sha256": _row_digest(ages), "changed_rows": len(changed),
                  "changed_ordinals_sha256": _row_digest(changed)}
    meta = {**prev, "rung": RUNG, "separated_preparation_id": old.prepared_id,
            "separated_partition_id": prev["partition_id"], "partition_id": record["partition_id"],
            "fit_state": state, "fit_state_id": canonical_hash(state), "group_transition": transition,
            "training_scaler_mean": scale_state["mean"], "training_scaler_scale": scale_state["scale"],
            "matrix_sha256": hashes}
    # The archived ADB worker receives scaled nonprotected features and appends
    # exactly one raw protected feature. Rebuild its boundary on the new groups.
    _, boundary = rng.single._worker_inputs(replace(old, parts=parts, metadata=meta))
    meta.update(adb_boundary=boundary, adb_boundary_id=canonical_hash(boundary))
    return PreparedGermanGroup(parts, meta, old.adb_script, old.legacy_labels, old.source_labels, canonical_hash(meta))


def prepare_german_group(archive_path, dataset, legacy_seed):
    old = rng.prepare_separated_rng(archive_path, dataset, legacy_seed)
    prepared = apply_german_group(old)
    # The predecessor has authenticated the full reviewed protocol. On German,
    # its new partition ID binds corrected groups as well as ordered rows and y.
    protocol = json.loads(favorable.RUNG_PROTOCOL.read_bytes())
    binding = protocol["bindings"][f"{dataset}/{legacy_seed}"][RUNG]
    if binding != {"partition_id": prepared.metadata["partition_id"], "split_seed": legacy_seed, "split_manifest_id": None}:
        raise ValueError("German group rung differs from the reviewed partition and split seed")
    return prepared


def run_german_group(prepared, family):
    """Run a German family with corrected groups throughout, or dispatch the original alias."""
    from scripts.legacy_german_group_audit import describe_german_outputs

    prep = prepared.metadata
    dataset, seed = prep["dataset"], prep["legacy_seed"]
    config = resolve_rung(dataset, family, seed, RUNG)
    if config["rung"] == rng.RUNG:
        return rng.run_separated_rng(prepared, family)
    if not isinstance(prepared, PreparedGermanGroup) or prep.get("rung") != RUNG:
        raise ValueError("Expected corrected German group inputs")
    worker = rng._checked_worker(prepared)
    if prep["rng_seeds"] != {k: config[k] for k in rng.SEED_ROLES}:
        raise ValueError("Effective RNG seeds differ from the separated-RNG assignments")
    fit_seed, adb_seed, decision_seed = (config[k] for k in ("training_seed", "adb_training_seed", "prediction_seed"))
    sources = {p: sha(ROOT / p) for p in ADAPTER_SOURCES}
    implementation = canonical_hash({"rung": RUNG, "sources": sources, "reference": capture_provenance(),
                                     "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")})
    common = {"dataset": dataset, "family": family, "legacy_seed": seed, "rung": RUNG,
              "implementation_id": implementation, "preparation_id": prepared.prepared_id}
    stages, arrays = {}, {}
    for name, part in prepared.parts.items():
        historical, source = prepared.legacy_labels[name], prepared.source_labels[name]
        if not np.array_equal(historical, 1 - part.y) or not np.array_equal(source, np.where(part.y == 1, "0", "1")):
            raise ValueError(f"{name}: original labels differ from the verified German mapping")
        arrays.update({f"{name}_ordinals": part.rows, f"{name}_y": part.y, f"{name}_a": part.a,
                       f"{name}_legacy_y": historical, f"{name}_source_label": source})

    baseline = {**common, "method": "baseline", "training_seed": fit_seed}
    legacy._run_stage("baseline", baseline, stages, arrays, prepared,
                      lambda stage: rng._family_predictions(prepared, family, None, fit_seed, stage))
    start = perf_counter()
    weight_error = None
    try:
        weights = rng._weights(prepared)
        weight_id = legacy._array_hash(weights)
        arrays["reweighing_weights"] = weights
    except Exception as exc:
        weights, weight_id = None, None
        weight_error = f"Reweighing transform failed: {type(exc).__name__}: {exc}"
    transform_seconds = perf_counter() - start
    reweighted = {**common, "method": "reweighing", "weight_sha256": weight_id, "training_seed": fit_seed}
    legacy._run_stage("reweighing", reweighted, stages, arrays, prepared,
                      lambda stage: rng._family_predictions(prepared, family, weights, fit_seed, stage), blocked=weight_error)
    stages["reweighing"]["weight_transform_seconds"] = transform_seconds
    large = len(prepared.parts["train"].rows) > 30000
    adb = {**common, "method": "adb", "training_seed": adb_seed, "weight_sha256": weight_id,
           "archived_subprocess_sha256": prep["adb_subprocess_sha256"], "hidden_units": 200,
           "num_epochs": 150 if large else 50, "batch_size": 512 if large else 256}
    legacy._run_stage("adb", adb, stages, arrays, prepared,
                      lambda stage: legacy._adversary(rng._legacy_inputs(worker, adb_seed), family, weights, stage),
                      blocked=weight_error)
    adb_stage = stages["adb"]
    parent_id = canonical_hash({"run_id": adb_stage["run_id"], "output_sha256": adb_stage.get("output_sha256")})
    adb_stage["parent_artifact_id"] = parent_id
    for cost in legacy.CONSTRAINTS:
        candidate = ceo_candidate_identity(parent_id=parent_id, partition_id=prep["partition_id"],
                                           implementation_id=implementation, cost_constraint=cost, prediction_seed=decision_seed)
        identity = {k: v for k, v in candidate.items() if k != "candidate_id"}
        legacy._run_stage("ceo_" + cost, identity, stages, arrays, prepared,
                          lambda stage: legacy._ceo(rng._legacy_inputs(prepared, decision_seed), arrays, cost, stage),
                          blocked=None if adb_stage["status"] == "success" else "ADB parent unavailable")
    rng._run_guard(stages, arrays, common, prepared)
    meta = {"dataset": dataset, "family": family, "legacy_seed": seed, "rung": RUNG, "branch": RUNG,
            "model_seed": fit_seed, "seed_roles": config, "preparation": prep, "source_files_sha256": sources,
            "implementation_id": implementation, "stages": stages,
            "predictor_fit_attempts": sum(s["predictor_fit_attempts"] for s in stages.values())}
    meta["truthful_outputs"] = describe_german_outputs(meta, arrays)
    return meta, arrays
