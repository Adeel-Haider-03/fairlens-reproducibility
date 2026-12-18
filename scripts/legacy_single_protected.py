"""Track L's single protected-feature correction and truthful family-stage outputs."""
from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import hashlib
import json
import os

import numpy as np
import pandas as pd

from research.artifacts import canonical_hash, capture_provenance
from scripts import legacy_compatibility as legacy
from scripts import legacy_training_preprocessing as training
from scripts.legacy_rung_protocol import resolve_rung
from scripts.run_measured_pilot import ROOT, sha


RUNG = "single_protected_and_truthful_labels"
ADAPTER_SOURCES = (*training.ADAPTER_SOURCES, "scripts/legacy_single_protected.py",
                   "scripts/legacy_truthful_outputs.py")
# Working-copy member verified against the v1.0-fyp tag in the November 21 accounting.
WORKER_SHA256 = "125f75ebdeaf0bf03a58d269ed1d62e76bb676e08e1968afb91c5c5eb32ad24e"


@dataclass
class PreparedSingle(training.PreparedTraining):
    """Keep the preceding rung's full matrices, plus the checked ADB input contract."""
    prepared_id: str


def _dataset_builder(script, protected, target, worker_names):
    """Isolate the exact dataset constructor from the pinned worker for a no-fit boundary check."""
    from aif360.datasets import BinaryLabelDataset

    if hashlib.sha256(script).hexdigest() != WORKER_SHA256:
        raise ValueError("Only the preserved ADB worker can supply the estimator input constructor")
    main, = (node for node in ast.parse(script).body if isinstance(node, ast.FunctionDef) and node.name == "main")
    builder, = (node for node in main.body if isinstance(node, ast.FunctionDef) and node.name == "make_ds")
    scope = {"BinaryLabelDataset": BinaryLabelDataset, "pd": pd, "protected": protected,
             "target": target, "feat_names": worker_names}
    exec(compile(ast.Module([builder], []), "v1.0-fyp:_run_adb_subprocess.py", "exec"), scope)
    return scope["make_ds"]


def _worker_inputs(prepared):
    """Inspect the AIF360 .features supplied to fit/predict after the worker appends the raw group."""
    meta = prepared.metadata
    names, protected = meta["feature_names"], meta["protected_attribute"]
    if len(names) < 2 or len(set(names)) != len(names) or names[-1] != protected:
        raise ValueError("Expected unique historical predictor names with the protected attribute last")
    worker_names = [f"x{i}" for i in range(len(names) - 1)]
    actual_names = [*worker_names, protected]
    build = _dataset_builder(prepared.adb_script, protected, meta["target_column"], worker_names)
    records, parts = {}, {}
    for name, original in prepared.parts.items():
        # Serialized separately in the tagged worker's X/prot/labels arguments.
        # The raw binary group enters as both the last estimator feature and
        # AIF360 protected metadata, after the second (scaled) copy is removed.
        matrix = original.scaled[:, :-1]
        dataset = build(matrix, original.a, original.y)
        groups, labels = dataset.protected_attributes.ravel(), dataset.labels.ravel()
        if (dataset.feature_names != actual_names or dataset.protected_attribute_names != [protected]
                or dataset.features.shape != original.x.shape
                or not np.array_equal(dataset.features[:, :-1], matrix)
                or not np.array_equal(dataset.features[:, -1], original.a)
                or not np.array_equal(groups, original.a) or not np.array_equal(labels, original.y)):
            raise ValueError(f"{name}: archived ADB estimator input differs from the single-copy contract")
        records[name] = {"payload_shape": list(matrix.shape), "payload_sha256": legacy._array_hash(matrix),
                         "estimator_shape": list(dataset.features.shape),
                         "estimator_sha256": legacy._array_hash(dataset.features),
                         "protected_metadata_sha256": legacy._array_hash(groups), "labels_sha256": legacy._array_hash(labels)}
        parts[name] = replace(original, scaled=matrix)
    boundary = {"worker_sha256": WORKER_SHA256, "source_feature_names": names,
                "payload_feature_names": names[:-1], "estimator_feature_names": actual_names,
                "protected_attribute": protected, "protected_feature_index": len(names) - 1, "partitions": records}
    return replace(prepared, parts=parts), boundary


def apply_single_protected(training_prepared):
    """Accept verified training-only preparation. No transformations or predictors are refitted."""
    if not isinstance(training_prepared, training.PreparedTraining) or training_prepared.metadata.get("rung") != training.RUNG:
        raise ValueError("Expected training-only preprocessing as the preceding rung")
    training._verify_prepared(training_prepared)
    old = training_prepared
    _, boundary = _worker_inputs(old)
    metadata = {**old.metadata, "rung": RUNG, "training_preparation_id": canonical_hash(old.metadata),
                "adb_boundary": boundary, "adb_boundary_id": canonical_hash(boundary),
                "adb_feature_names": boundary["estimator_feature_names"]}
    return PreparedSingle(old.parts, metadata, old.adb_script, old.legacy_labels, old.source_labels,
                          canonical_hash(metadata))


def prepare_single_protected(archive_path, dataset, legacy_seed):
    prior = training.prepare_training_preprocessing(archive_path, dataset, legacy_seed)
    protocol = json.loads(training.favorable.RUNG_PROTOCOL.read_bytes())
    binding = protocol["bindings"][f"{dataset}/{legacy_seed}"][RUNG]
    if binding != {"partition_id": prior.metadata["partition_id"], "split_seed": legacy_seed, "split_manifest_id": None}:
        raise ValueError("Single-protected rung differs from the reviewed training-only partition")
    return apply_single_protected(prior)


def run_single_protected(prepared, family):
    """Execute original family recipes and publish each raw model, policy decision and actual output lineage."""
    from scripts.legacy_truthful_outputs import describe_outputs

    if not isinstance(prepared, PreparedSingle) or prepared.metadata.get("rung") != RUNG:
        raise ValueError("Expected a verified single-protected-feature rung")
    # This separately captured digest binds the predecessor ID, seed and all
    # source settings before any later mutation of the preparation dictionary.
    if canonical_hash(prepared.metadata) != prepared.prepared_id:
        raise ValueError("Single-protected preparation differs from the verified predecessor and input contract")
    training._verify_prepared(prepared)
    worker, actual = _worker_inputs(prepared)
    prep = prepared.metadata
    if (actual != prep["adb_boundary"] or canonical_hash(actual) != prep["adb_boundary_id"]
            or actual["estimator_feature_names"] != prep["adb_feature_names"]):
        raise ValueError("Estimator input boundary differs from the recorded single-protected preparation")
    dataset, seed = prep["dataset"], prep["legacy_seed"]
    config = resolve_rung(dataset, family, seed, RUNG)
    bindings = {f: sha(ROOT / f) for f in ADAPTER_SOURCES}
    implementation = canonical_hash({"rung": RUNG, "sources": bindings, "reference": capture_provenance(),
                                     "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")})
    common = {"dataset": dataset, "family": family, "legacy_seed": seed, "rung": RUNG,
              "implementation_id": implementation, "preparation_id": prepared.prepared_id}
    stages, arrays = {}, {}
    for name, part in prepared.parts.items():
        arrays.update({f"{name}_ordinals": part.rows, f"{name}_y": part.y, f"{name}_a": part.a,
                       f"{name}_legacy_y": prepared.legacy_labels[name],
                       f"{name}_source_label": prepared.source_labels[name]})
    indices = np.arange(len(prepared.parts["train"].rows))
    identity = {**common, "method": "baseline", "training_seed": config["training_seed"]}
    legacy._run_stage("baseline", identity, stages, arrays, prepared,
                      lambda s: legacy._baseline(prepared, family, indices, None, s))
    # Only ADB consumes the .scaled field. The reweighted family consumes .x
    # and CEO receives precisely the scores emitted by this single-copy ADB.
    legacy._run_mitigation(worker, family, arrays, stages, common, config, indices)
    metadata = {"dataset": dataset, "legacy_seed": seed, "family": family, "rung": RUNG, "branch": RUNG,
                "model_seed": config["training_seed"], "seed_roles": config, "preparation": prep,
                "source_files_sha256": bindings, "implementation_id": implementation, "stages": stages,
                "predictor_fit_attempts": sum(s["predictor_fit_attempts"] for s in stages.values())}
    metadata["truthful_outputs"] = describe_outputs(metadata, arrays)
    return metadata, arrays
