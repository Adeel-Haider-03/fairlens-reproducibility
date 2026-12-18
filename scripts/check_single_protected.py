"""Verify Track L's single protected predictor and replay the sources of saved predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.environment import environment_identity
from research.evaluation import evaluate_predictions
from research.registry import DATASETS, LEGACY_FAMILIES
from scripts.check_favorable_labels import ARCHIVE, PROTOCOL, PROTOCOL_SHA256, require
from scripts.legacy_accounting import ARCHIVE_HASH, MANIFEST, MANIFEST_HASH
from scripts.legacy_compatibility import PARTITIONS, _array_hash
from scripts.legacy_partition_accounting import SEEDS
from scripts.legacy_pilot_audit import HISTORICAL
from scripts.legacy_rung_protocol import resolve_rung
from scripts import legacy_training_preprocessing as training
from scripts.run_measured_pilot import ROOT, read, sha, write_new


RUNG = "single_protected_and_truthful_labels"
PREVIOUS = ROOT / "docs/phase2/legacy_training_preprocessing_2026-11-23.json"
PREVIOUS_SHA256 = "42adf02ff3385b87a44240b1a99e0cc4064dd055d3a805c1e1285fc20b08abe3"


def check_boundary(preparation, parent):
    """Derive the expected estimator input from the preceding rung, independent of the adapter."""
    old = parent.metadata
    require(old["rung"] == training.RUNG and preparation["rung"] == RUNG and
            preparation["training_preparation_id"] == canonical_hash(old), "Different training preparation")
    training._verify_prepared(parent)
    require(all(preparation.get(key) == value for key, value in old.items()
                if key not in ("rung", "adb_feature_names")), "A preceding-rung setting changed")
    names, protected = old["feature_names"], old["protected_attribute"]
    require(names[-1] == protected and names.count(protected) == 1, "Ambiguous protected feature origin")
    expected_names = [*(f"x{i}" for i in range(len(names) - 1)), protected]
    require(old["adb_feature_names"] == [*expected_names[:-1], f"x{len(names)-1}", protected] and
            preparation["adb_feature_names"] == expected_names, "Unexpected change to ADB feature names")
    boundary = preparation["adb_boundary"]
    require(boundary["source_feature_names"] == names and boundary["payload_feature_names"] == names[:-1] and
            boundary["estimator_feature_names"] == expected_names and boundary["protected_attribute"] == protected and
            boundary["protected_feature_index"] == len(names)-1 and set(boundary["partitions"]) == set(PARTITIONS) and
            boundary["worker_sha256"] == hashlib.sha256(parent.adb_script).hexdigest() and
            preparation["adb_boundary_id"] == canonical_hash(boundary), "ADB boundary identity differs")
    evidence = {}
    for name in PARTITIONS:
        part = parent.parts[name]
        # The tagged worker appended raw A as its final feature in both recipes.
        # The old payload also carried scaled A in the last anonymous column.
        previous = np.column_stack((part.scaled, part.a))
        removed_column = len(names)-1
        corrected = np.delete(previous, removed_column, axis=1)
        payload = part.scaled[:, :removed_column]
        expected = {"estimator_shape": list(corrected.shape), "estimator_sha256": _array_hash(corrected),
                    "payload_shape": list(payload.shape), "payload_sha256": _array_hash(payload),
                    "protected_metadata_sha256": _array_hash(part.a.astype(float)),
                    "labels_sha256": _array_hash(part.y.astype(float))}
        observed = boundary["partitions"][name]
        require(all(observed.get(k) == v for k, v in expected.items()),
                f"{name} worker input differs from removing only scaled {protected}")
        evidence[name] = {**expected, "preceding_estimator_shape": list(previous.shape),
                          "preceding_estimator_sha256": _array_hash(previous),
                          "ordinary_predictors_sha256": _array_hash(part.x),
                          "ordinals_sha256": old["partition_ordinals_sha256"][name]}
    return evidence


def audit_single_outputs(metadata, arrays, training_prepared):
    """Replay metrics, lineage and guard decisions against the supplied preceding preparation."""
    from scripts.legacy_single_protected import ADAPTER_SOURCES
    from scripts.legacy_truthful_outputs import verify_truthful_outputs

    prep = metadata["preparation"]
    check_boundary(prep, training_prepared)
    require(metadata["branch"] == metadata["rung"] == RUNG and metadata["dataset"] == prep["dataset"] and
            metadata["legacy_seed"] == prep["legacy_seed"], "Unexpected task or rung")
    recipe = resolve_rung(metadata["dataset"], metadata["family"], metadata["legacy_seed"], RUNG)
    sources = {path: sha(ROOT / path) for path in ADAPTER_SOURCES}
    implementation = canonical_hash({"rung": RUNG, "sources": sources, "reference": capture_provenance(),
                                     "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")})
    require(metadata["source_files_sha256"] == sources and metadata["implementation_id"] == implementation and
            metadata["seed_roles"] == recipe, "Stage implementation or seed settings differ")
    expected_keys = set()
    for name, part in training_prepared.parts.items():
        vectors = {"ordinals": part.rows, "a": part.a, "y": part.y,
                   "legacy_y": training_prepared.legacy_labels[name], "source_label": training_prepared.source_labels[name]}
        for field, expected in vectors.items():
            key = f"{name}_{field}"
            require(key in arrays and _array_hash(arrays[key]) == _array_hash(expected), f"Saved {key} differs")
            expected_keys.add(key)
    stages = metadata["stages"]
    train = training_prepared.parts["train"]
    adb_recipe = {"training_seed": recipe["adb_training_seed"], "hidden_units": 200,
                  "num_epochs": 150 if len(train.rows) > 30000 else 50,
                  "batch_size": 512 if len(train.rows) > 30000 else 256,
                  "archived_subprocess_sha256": prep["adb_subprocess_sha256"]}
    require(stages["reweighing"]["identity"]["training_seed"] == recipe["training_seed"] and
            all(stages["adb"]["identity"].get(k) == v for k, v in adb_recipe.items()),
            "Changed family or ADB identity")
    weights = "reweighing_weights"
    if weights in arrays:
        # For the tagged unit-weight source, w(a,y) = n(a)*n(y)/(n*n(a,y)).
        # Index only observed cells so an absent group/class pair does not divide by zero.
        group, label = train.a.astype(int), train.y.astype(int)
        counts = np.bincount(2 * group + label, minlength=4).astype(float).reshape(2, 2)
        expected = (counts.sum(axis=1)[group] * counts.sum(axis=0)[label]
                    / (len(group) * counts[group, label]))
        require(np.array_equal(arrays[weights], expected), "Weights differ from training group and label counts")
        expected_keys.add(weights)
    # Checks every stage ID and raw output hash and replays historical selection
    # on validation predictions. This also handles valid zero-fit majority fallbacks.
    truth = verify_truthful_outputs(metadata, arrays)
    metrics = {}
    for name in HISTORICAL:
        if name == "historical_guard" or stages[name]["status"] != "success":
            continue
        metrics[name] = {}
        for partition in ("validation", "test"):
            label_key, score_key = (f"{name}_{partition}_{field}" for field in ("labels", "scores"))
            expected_keys.update((label_key, score_key))
            metrics[name][partition] = evaluate_predictions(
                arrays[f"{partition}_y"], arrays[label_key], arrays[f"{partition}_a"], arrays[score_key],
                score_semantics="outcome_probability")
    require(set(arrays) == expected_keys, "Unexpected arrays for the declared stage outcomes")
    return metrics, {"rung": RUNG, "partition_id": prep["partition_id"], "adb_boundary_id": prep["adb_boundary_id"],
                     "status_counts": truth["status_counts"], "predictor_fit_attempts": metadata["predictor_fit_attempts"],
                     "truthful_outputs": truth}


def registered_nodes(manifest, previous):
    nodes = {}
    for node in manifest["nodes"]:
        if node["kind"] != "legacy_task":
            continue
        spec = node["spec"]
        ds, seed, family = spec["dataset"], spec["legacy_seed"], spec["family"]
        if f"{ds}:{seed}:{family}:{RUNG}" not in node["memberships"]:
            continue
        require({key for key, enabled in spec["corrections"].items() if enabled} ==
                {"favorable_labels", training.RUNG, RUNG}, "Incorrect cumulative corrections")
        before, after = (resolve_rung(ds, family, seed, rung) for rung in (training.RUNG, RUNG))
        require({**before, "rung": RUNG} == after, "Changed split, group, outcome or RNG setting")
        key = (ds, seed, family)
        require(key not in nodes, "Duplicate registered task")
        nodes[key] = node["node_id"]
    expected = {(ds, s, f) for ds in DATASETS for s in SEEDS for f in LEGACY_FAMILIES}
    old_ids = {previous["datasets"][ds][str(s)]["registered_tasks"][f] for ds, s, f in expected}
    require(set(nodes) == expected and len(set(nodes.values())) == len(expected) and
            old_ids.isdisjoint(nodes.values()), "Missing or aliased registered tasks")
    return nodes


def build_report(archive):
    from scripts.legacy_single_protected import ADAPTER_SOURCES, apply_single_protected

    for path, digest in ((PREVIOUS, PREVIOUS_SHA256), (archive, ARCHIVE_HASH), (MANIFEST, MANIFEST_HASH),
                         (PROTOCOL, PROTOCOL_SHA256)):
        require(sha(path) == digest, f"Bound evidence differs: {path}")
    previous, manifest, protocol = read(PREVIOUS), read(MANIFEST), read(PROTOCOL)
    require(all(sha(ROOT / p) == digest for p, digest in previous["source_files_sha256"].items()),
            "Preceding-rung source differs")
    environment = canonical_hash(environment_identity())
    require(environment == manifest["environment_id"] and
            capture_provenance()["code_and_config_sha256"] == manifest["provenance"]["code_and_config_sha256"],
            "Different reference environment or scientific sources")
    nodes = registered_nodes(manifest, previous)
    del manifest
    datasets = {}
    for ds in DATASETS:
        cells = {}
        for seed in SEEDS:
            parent = training.prepare_training_preprocessing(archive, ds, seed)
            old = previous["datasets"][ds][str(seed)]
            require(all(old[key] == parent.metadata[key] for key in
                        ("fit_state_id", "fit_state", "partition_id", "favorable_preparation_id")) and
                    all(old["partitions"][p]["matrix_sha256"] == parent.metadata["matrix_sha256"][p]
                        for p in PARTITIONS), "Reconstructed training inputs differ from preceding evidence")
            bindings = protocol["bindings"][f"{ds}/{seed}"]
            require(bindings[RUNG] == bindings[training.RUNG] ==
                    {"partition_id": old["partition_id"], "split_manifest_id": None, "split_seed": seed},
                    "Different partition in reviewed protocol")
            prep = apply_single_protected(parent).metadata
            partitions = check_boundary(prep, parent)
            cells[str(seed)] = {"partition_id": old["partition_id"], "fit_state_id": old["fit_state_id"],
                                "adb_boundary_id": prep["adb_boundary_id"], "partitions": partitions,
                                "source_features": prep["feature_names"], "adb_feature_names": prep["adb_feature_names"],
                                "registered_tasks": {family: nodes[ds, seed, family] for family in LEGACY_FAMILIES}}
        datasets[ds] = cells
    files = {*ADAPTER_SOURCES, "scripts/check_single_protected.py", "scripts/legacy_pilot_audit.py",
             "scripts/check_favorable_labels.py"}
    payload = {"schema_version": 1, "kind": "track_l_single_protected_preparation", "datasets": datasets,
               "preceding_evidence_sha256": PREVIOUS_SHA256, "manifest_sha256": MANIFEST_HASH,
               "archive_sha256": ARCHIVE_HASH, "rung_protocol_sha256": PROTOCOL_SHA256, "environment_id": environment,
               "source_files_sha256": {name: sha(ROOT / name) for name in sorted(files)},
               "dataset_split_pairs": sum(map(len, datasets.values())), "registry_tasks": len(nodes),
               "adb_partitions_checked": sum(len(c["partitions"]) for cells in datasets.values() for c in cells.values()),
               "predictor_fit_calls": 0}
    return {**payload, "report_id": canonical_hash(payload)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path, help="write a new immutable preparation report")
    action.add_argument("--verify", type=Path, help="rebuild and compare a saved preparation report")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    report = build_report(args.archive)
    if args.output:
        write_new(args.output, report)
    if args.verify:
        require(report == read(args.verify), "Saved single-protected evidence differs from replay")
    print(json.dumps({k: report[k] for k in ("report_id", "dataset_split_pairs", "registry_tasks",
                                             "adb_partitions_checked", "predictor_fit_calls")}))


if __name__ == "__main__":
    main()
