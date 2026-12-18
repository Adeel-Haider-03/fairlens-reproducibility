"""Dispatch bound T2 requests and authenticate their inputs before fitting and on replay."""
import hashlib
import os

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from scripts import legacy_compatibility as legacy
from scripts import legacy_favorable_labels as favorable
from scripts import legacy_german_group as german
from scripts import legacy_joint_split as joint
from scripts import legacy_onehot as onehot
from scripts import legacy_separated_rng as rng
from scripts import legacy_single_protected as single
from scripts import legacy_training_preprocessing as training
from scripts.legacy_accounting import ARCHIVE_HASH, require
from scripts.legacy_balancing import make_d18_plan
from scripts.legacy_partition_accounting import _row_digest
from scripts.legacy_rung_protocol import _verified_json, resolve_rung
from scripts.run_measured_pilot import ROOT, sha


# D18 uses exactly the historical preparation and estimator. Only the training
# positions differ. The non-German aliases already resolve to separated_rng.
HISTORICAL_SOURCES = ("scripts/legacy_compatibility.py", "scripts/legacy_partition_accounting.py",
                      "scripts/legacy_balancing.py", "scripts/legacy_rung_protocol.py")
ADAPTERS = {
    "historical": (legacy.prepare_historical, legacy.run_historical, HISTORICAL_SOURCES),
    favorable.RUNG: (favorable.prepare_favorable_labels, favorable.run_favorable_labels, favorable.ADAPTER_SOURCES),
    training.RUNG: (training.prepare_training_preprocessing, training.run_training_preprocessing, training.ADAPTER_SOURCES),
    single.RUNG: (single.prepare_single_protected, single.run_single_protected, single.ADAPTER_SOURCES),
    rng.RUNG: (rng.prepare_separated_rng, rng.run_separated_rng, rng.ADAPTER_SOURCES),
    german.RUNG: (german.prepare_german_group, german.run_german_group, german.ADAPTER_SOURCES),
    joint.RUNG: (joint.prepare_joint_split, joint.run_joint_split, joint.ADAPTER_SOURCES),
    onehot.RUNG: (onehot.prepare_onehot, onehot.run_onehot, onehot.ADAPTER_SOURCES),
}


def _recipe(task):
    ds, seed, family = task["dataset"], task["legacy_seed"], task["family"]
    d18 = task["rung"] == "d18"
    rung = "historical" if d18 else task["rung"]
    roles = resolve_rung(ds, family, seed, rung)
    if d18:
        require(ds == "adult" and task["kind"] == "legacy_fit" and task["rungs"] == [],
                "D18 requires an Adult historical baseline")
        expected = dict(split_seed=seed, training_seed=roles["training_seed"], sampler_seed=6000)
    else:
        require(task["kind"] == "legacy_task" and rung == roles["rung"] and rung in task["rungs"] and
                all(resolve_rung(ds, family, seed, label) == roles for label in task["rungs"]),
                "Unexpected rung or alias assignment")
        expected = {k: roles[k] for k in rng.SEED_ROLES}
    require(task["seed_roles"] == expected, "Bound RNG roles differ from the historical recipe")
    return roles


def _evidence(dataset, seed):
    """Follow the preparation reports' embedded checksums back to the first correction."""
    digest = "bb0ca6d11dd84c4aa89296ed0a279a8d4fba9504f948267b23b8238791cfcd5b"
    cells = {}
    for name in ("onehot", "joint_split", "german_group", "separated_rng", "single_protected",
                 "training_preprocessing", "favorable_labels"):
        path = ROOT / "docs/phase2" / f"legacy_{name}_2026-11-23.json"
        report = _verified_json(path, digest)
        data = report["datasets"][dataset]
        cells[name] = data.get("cells", data)[str(seed)]
        digest = report.get("preceding_evidence_sha256", report.get("favorable_evidence_sha256"))
    return cells


def _check_predictors(prepared, roles):
    """Check the matrices against the independent no-fit ladder evidence."""
    prep, rung = prepared.metadata, roles["rung"]
    cells = _evidence(roles["dataset"], roles["legacy_seed"])
    train = cells["training_preprocessing"]
    if rung in ("historical", favorable.RUNG):
        if rung == favorable.RUNG:
            require(canonical_hash(prep) == train["favorable_preparation_id"], "Favorable preparation differs")
        # The label-only rung retained both exact historical predictor matrices.
        for name, part in prepared.parts.items():
            old = cells["favorable_labels"]["partitions"][name]
            require(legacy._array_hash(part.x) == old["predictors_sha256"] and
                    legacy._array_hash(part.scaled) == old["scaled_predictors_sha256"],
                    f"{name} historical predictors differ")
        return
    training._verify_prepared(prepared)
    if rung == training.RUNG:
        require(all(prep[k] == train[k] for k in ("favorable_preparation_id", "fit_state_id", "partition_id"))
                and all(prep["matrix_sha256"][p] == train["partitions"][p]["matrix_sha256"]
                        for p in legacy.PARTITIONS), "Training-only preprocessing differs")
        return
    if rung == single.RUNG:
        expected = cells["separated_rng"]["single_preparation_id"]
    else:
        expected = cells["joint_split" if rung == joint.RUNG else rung]["preparation_id"]
        require(prep["rng_seeds"] == {k: roles[k] for k in rng.SEED_ROLES}, "Prepared RNG roles differ")
    require(canonical_hash(prep) == prepared.prepared_id == expected, "Prepared adapter identity differs")


def _check_inputs(task, prepared, arrays=None):
    roles = _recipe(task)
    prep, ds, seed = prepared.metadata, task["dataset"], task["legacy_seed"]
    protocol = joint._reviewed_protocol()
    binding = protocol["bindings"][f"{ds}/{seed}"][roles["rung"]]
    record = protocol["partitions"][binding["partition_id"]]
    require(prep["dataset"] == ds and prep["legacy_seed"] == seed and
            prep.get("rung", "historical") == roles["rung"] and
            binding["split_seed"] == roles["split_seed"] == prep.get("split_seed", seed) and
            binding["split_manifest_id"] == task["split_manifest_id"] == prep.get("split_manifest_id") and
            binding["partition_id"] == task["partition_id"] == prep["partition_id"] and
            prep["data_sha256"] == record["raw_sha256"] and prep["archive_sha256"] == ARCHIVE_HASH and
            hashlib.sha256(prepared.adb_script).hexdigest() == prep["adb_subprocess_sha256"] == single.WORKER_SHA256
            and set(prepared.parts) == set(legacy.PARTITIONS), "Prepared task, partition, source or ADB worker differs")
    if task["rung"] != "d18":
        minimum = min(record["validation_group_counts"].values())
        require(task["minimum_validation_group"] == minimum and task["guard_support_eligible"] == (minimum >= 50),
                "Validation support differs from the binding")
    for name, part in prepared.parts.items():
        rows = part.rows
        require(rows.ndim == 1 and rows.dtype.kind in "iu" and len(rows) == prep["partition_rows"][name] and
                _row_digest(rows) == record["partition_ordinals_sha256"][name] == prep["partition_ordinals_sha256"][name]
                and all(v.shape == rows.shape and np.isin(v, (0, 1)).all() and
                        _row_digest(v) == record["ordered_labels_and_groups"][name][key]
                        for v, key in ((part.y, "y_sha256"), (part.a, "a_sha256"))),
                f"{name} row order, labels or groups differ from the reviewed partition")
        vectors = {"ordinals": rows, "y": part.y, "a": part.a}
        if roles["favorable_labels"]:
            source, original = prepared.source_labels[name], prepared.legacy_labels[name]
            target = prep["target_mapping"]
            require(np.isin(source, target["allowed_values"]).all() and
                    np.array_equal(np.isin(source, target["favorable_values"]), part.y) and
                    np.array_equal(original, part.y if ds == "adult" else 1 - part.y),
                    f"{name} source or legacy outcome mapping differs")
            vectors.update(source_label=source, legacy_y=original)
        if arrays is not None:
            for field, value in vectors.items():
                key = f"{name}_{field}"
                require(key in arrays and arrays[key].dtype == value.dtype and np.array_equal(arrays[key], value),
                        f"Saved {key} differs from prepared inputs")
    _check_predictors(prepared, roles)
    return roles


def _d18_plan(task, prepared):
    train = prepared.parts["train"]
    plan = make_d18_plan(train.rows, train.y)
    accounting = _verified_json(legacy.LEDGER, legacy.LEDGER_HASH)
    cell, = (p for p in accounting["historical_partitions"]["adult"] if p["legacy_seed"] == task["legacy_seed"])
    expected = cell["d18"]
    require(canonical_hash(expected) == task["sampling_plan_sha256"] and
            all(plan.metadata[k] == v for k, v in expected.items()), "D18 plan differs from archived accounting")
    return plan


def prepare_task(task, archive_path):
    """Reconstruct a preparation from the bound archive without fitting a predictor."""
    prepare, _, _ = ADAPTERS[_recipe(task)["rung"]]
    prepared = prepare(archive_path, task["dataset"], task["legacy_seed"])
    _check_inputs(task, prepared)
    return prepared


def run_task(task, prepared):
    """Fit only the requested task. Refuse swapped preparations before any predictor runs."""
    _, run, _ = ADAPTERS[_check_inputs(task, prepared)["rung"]]
    if task["rung"] == "d18":
        _d18_plan(task, prepared)
        return run(prepared, task["family"], d18=True)
    return run(prepared, task["family"])


def audit_inputs(task, prepared, meta, arrays, *, provenance_id=None):
    """Check fresh or deserialized results against an independently reconstructed preparation."""
    roles = _check_inputs(task, prepared, arrays)
    rung = roles["rung"]
    sources = {p: sha(ROOT / p) for p in ADAPTERS[rung][2]}
    implementation = {"sources": sources, "reference": capture_provenance(), "LOKY_MAX_CPU_COUNT": "6"}
    if provenance_id is not None:
        require(canonical_hash(implementation["reference"]) == provenance_id, "D20 provenance changed")
    if rung != "historical":
        implementation["rung"] = rung
    require(os.environ.get("LOKY_MAX_CPU_COUNT") == "6" and meta["source_files_sha256"] == sources
            and meta["implementation_id"] == canonical_hash(implementation), "Adapter or reference environment differs")
    require(all(meta[k] == task[k] for k in ("dataset", "family", "legacy_seed")) and
            meta["branch"] == task["rung"] and meta.get("rung", "historical") == rung and
            meta["model_seed"] == roles["training_seed"] and
            meta.get("seed_roles") == (None if rung == "historical" else roles) and
            canonical_hash(meta["preparation"]) == canonical_hash(prepared.metadata),
            "Saved task, preparation or effective seed roles differ")
    if task["rung"] == "d18":
        plan = _d18_plan(task, prepared)
        require(canonical_hash(meta["d18_sampling"]) == canonical_hash(plan.metadata) and
                arrays["d18_fit_ordinals"].dtype.kind in "iu" and
                np.array_equal(arrays["d18_fit_ordinals"], prepared.parts["train"].rows[plan.indices]),
                "D18 draws, multiplicities or final fit order differ")
    else:
        require("d18_sampling" not in meta and "comparator_baseline_id" not in meta,
                "Unexpected D18 evidence on a ladder task")
