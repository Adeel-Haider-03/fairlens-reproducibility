"""Check the training-only correction on every archived Track L split without predictor fits."""
import argparse
from pathlib import Path
import json

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.data import load_dataset, load_spec
from research.environment import environment_identity
from research.registry import DATASETS, LEGACY_FAMILIES
from scripts.check_favorable_labels import ARCHIVE, PROTOCOL, PROTOCOL_SHA256, require
from scripts.legacy_accounting import ARCHIVE_HASH, MANIFEST, MANIFEST_HASH
from scripts.legacy_compatibility import PARTITIONS, _array_hash
from scripts.legacy_favorable_labels import prepare_favorable_labels
from scripts.legacy_partition_accounting import SEEDS
from scripts.legacy_rung_protocol import resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha, write_new


PREVIOUS = ROOT / "docs/phase2/legacy_favorable_labels_2026-11-23.json"
PREVIOUS_SHA256 = "8fb0467f430fb6aa29e5d5d837797934050f0235b86a2ebb2c3ab8240ff23875"
RUNG = "training_only_preprocessing"


def check_held_out_partition(previous, prepared, frame, spec, partition):
    """Edit one held-out partition at a time and refit only the transformation."""
    from scripts.legacy_training_preprocessing import apply_training_preprocessing
    require(partition in ("validation", "test"), "Perturb validation or test predictors")
    rows = prepared.parts[partition].rows
    numeric, categorical = spec["numeric_features"][0], spec["categorical_features"][0]
    altered = frame.copy(deep=True)
    training = frame.iloc[prepared.parts["train"].rows]
    high = float(2 * training[numeric].abs().max() + 1)
    token = "__fairlens_held_out_category__"
    require(np.isfinite(high) and not training[categorical].eq(token).any(), "Invalid held-out probe values")
    altered.loc[rows, numeric] = high
    altered.loc[rows[::2], numeric] = np.nan
    altered.loc[rows, categorical] = token
    altered.loc[rows[::2], categorical] = np.nan
    result = apply_training_preprocessing(previous, altered, spec)
    require(prepared.metadata["fit_state"] == result.metadata["fit_state"] and
            prepared.metadata["fit_state_id"] == result.metadata["fit_state_id"],
            f"{partition} perturbation changed fitted parameters")
    for part in PARTITIONS:
        before, after = prepared.parts[part], result.parts[part]
        for field in ("rows", "y", "a"):
            require(np.array_equal(getattr(before, field), getattr(after, field)), "Perturbation changed row metadata")
        if part != partition:
            require(np.array_equal(before.x, after.x) and np.array_equal(before.scaled, after.scaled),
                    f"{partition} perturbation changed {part} features")
    test_matrix = result.parts[partition].x
    names = prepared.metadata["feature_names"]
    numeric_col, category_col = names.index(numeric), names.index(categorical)
    require(np.all(test_matrix[1::2, numeric_col] == high) and np.all(test_matrix[1::2, category_col] == -1),
            "Perturbed observations did not reach the expected numeric and unknown-category columns")
    require(np.all(test_matrix[::2, numeric_col] == prepared.metadata["fit_state"]["numeric_medians"][numeric]),
            "Held-out missing numeric values were not imputed with the training median")
    changed_rows = int(np.count_nonzero(np.any(test_matrix != prepared.parts[partition].x, axis=1)))
    require(changed_rows > 0, "Perturbation did not exercise held-out transformation")
    return {"numeric_feature": numeric, "categorical_feature": categorical, "changed_rows": changed_rows,
            "training_state_and_other_partitions_reproduced": True}


def registered_nodes(manifest, previous):
    nodes = {}
    for node in manifest["nodes"]:
        if node["kind"] != "legacy_task":
            continue
        spec = node["spec"]
        ds, seed, family = spec["dataset"], spec["legacy_seed"], spec["family"]
        if f"{ds}:{seed}:{family}:{RUNG}" not in node["memberships"]:
            continue
        require({k for k, v in spec["corrections"].items() if v} == {"favorable_labels", RUNG},
                "Incorrect cumulative flags on training-only task")
        old = previous["datasets"][ds]["cells"][str(seed)]["family_tasks"][family]
        recipe = resolve_rung(ds, family, seed, RUNG)
        require(all(recipe[k] == v for k, v in old["seed_roles"].items()), "RNG role changed on preprocessing rung")
        key = (ds, seed, family)
        require(key not in nodes and node["node_id"] != old["favorable_labels"], "Duplicate or aliased task")
        nodes[key] = node["node_id"]
    require(set(nodes) == {(ds, s, f) for ds in DATASETS for s in SEEDS for f in LEGACY_FAMILIES}
            and len(set(nodes.values())) == len(nodes), "Incomplete registered preprocessing task set")
    return nodes


def check_cell(previous, prepared, canonical, spec, protocol, previous_cell):
    from scripts.legacy_training_audit import audit_training_preparation
    audit_training_preparation(prepared, previous, canonical, spec, protocol)
    meta = prepared.metadata
    parts = {}
    for name in PARTITIONS:
        old, new = previous.parts[name], prepared.parts[name]
        evidence = previous_cell["partitions"][name]
        require(_array_hash(old.x) == evidence["predictors_sha256"] and
                _array_hash(old.scaled) == evidence["scaled_predictors_sha256"], "Preceding rung matrix differs")
        changed = (new.x != old.x)
        changed_cols = dict(zip(meta["feature_names"], np.count_nonzero(changed, axis=0).tolist()))
        parts[name] = {**meta["partition_diagnostics"][name], "rows": len(new.rows),
                       "changed_rows_from_favorable": int(changed.any(axis=1).sum()),
                       "changed_cells_by_feature": {k: v for k, v in changed_cols.items() if v},
                       "changed_scaled_rows_from_favorable": int(np.any(new.scaled != old.scaled, axis=1).sum()),
                       "matrix_sha256": meta["matrix_sha256"][name]}
    probes = {p: check_held_out_partition(previous, prepared, canonical.frame, spec, p) for p in ("validation", "test")}
    return {"fit_state": meta["fit_state"], "fit_state_id": meta["fit_state_id"],
            "favorable_preparation_id": meta["favorable_preparation_id"], "partition_id": meta["partition_id"],
            "partitions": parts, "held_out_probes": probes}


def build_report(archive):
    from scripts.legacy_training_preprocessing import ADAPTER_SOURCES, apply_training_preprocessing
    for path, digest in ((PREVIOUS, PREVIOUS_SHA256), (MANIFEST, MANIFEST_HASH), (archive, ARCHIVE_HASH),
                         (PROTOCOL, PROTOCOL_SHA256)):
        require(sha(path) == digest, f"Bound input differs: {path}")
    previous, manifest, protocol = read(PREVIOUS), read(MANIFEST), read(PROTOCOL)
    environment_id = canonical_hash(environment_identity())
    require(environment_id == manifest["environment_id"] and
            capture_provenance()["code_and_config_sha256"] == manifest["provenance"]["code_and_config_sha256"],
            "Expected bound scientific code and reference package versions")
    nodes = registered_nodes(manifest, previous)
    del manifest
    datasets = {}
    for dataset in DATASETS:
        canonical, spec = load_dataset(dataset), load_spec(dataset)
        cells = {}
        for seed in SEEDS:
            parent = prepare_favorable_labels(archive, dataset, seed)
            prepared = apply_training_preprocessing(parent, canonical.frame, spec)
            previous_cell = previous["datasets"][dataset]["cells"][str(seed)]
            cell = check_cell(parent, prepared, canonical, spec, protocol, previous_cell)
            cell["registered_tasks"] = {f: nodes[dataset, seed, f] for f in LEGACY_FAMILIES}
            cells[str(seed)] = cell
        datasets[dataset] = cells
    files = {*ADAPTER_SOURCES, "scripts/check_training_preprocessing.py", "scripts/check_favorable_labels.py",
             "scripts/legacy_training_audit.py"}
    payload = {"schema_version": 1, "kind": "track_l_training_only_preprocessing", "datasets": datasets,
               "manifest_sha256": MANIFEST_HASH, "environment_id": environment_id, "archive_sha256": ARCHIVE_HASH,
               "rung_protocol_sha256": PROTOCOL_SHA256, "favorable_evidence_sha256": PREVIOUS_SHA256,
               "registry_tasks": len(nodes), "dataset_split_pairs": sum(map(len, datasets.values())),
               "held_out_probes": sum(len(cell["held_out_probes"]) for cells in datasets.values() for cell in cells.values()),
               "source_files_sha256": {name: sha(ROOT / name) for name in sorted(files)}, "predictor_fit_calls": 0}
    return {**payload, "report_id": canonical_hash(payload)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path, help="write a new immutable report")
    action.add_argument("--verify", type=Path, help="reconstruct all evidence in a saved report")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    report = build_report(args.archive)
    if args.output:
        write_new(args.output, report)
    if args.verify:
        require(report == read(args.verify), "Training-only evidence differs on replay")
    print(json.dumps({k: report[k] for k in ("report_id", "dataset_split_pairs", "registry_tasks",
                                             "held_out_probes", "predictor_fit_calls")}))


if __name__ == "__main__":
    main()
