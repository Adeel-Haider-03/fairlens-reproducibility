"""Rebuild the Track L favorable-label inputs and compare them to the historical inputs.

This command checks all five legacy splits of each dataset. It prepares features
and verifies registered family assignments without executing a predictor.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.data import load_dataset
from research.registry import DATASETS, LEGACY_FAMILIES
from scripts.legacy_accounting import ARCHIVE_HASH, ARCHIVE_NAME, MANIFEST, MANIFEST_HASH
from scripts.legacy_compatibility import PARTITIONS, _array_hash, prepare_historical
from scripts.legacy_partition_accounting import SEEDS
from scripts.legacy_rung_protocol import resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha, write_new


RUNG = "favorable_labels"
PROTOCOL = ROOT / "docs/phase2/legacy_rung_protocol_2026-11-23.json"
PROTOCOL_SHA256 = "9ec97d07ca2a80d47eb7d2993cee92de282ea47d88ab686e834fd3a5dc23ad10"
ARCHIVE = ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME


def require(condition, message):
    if not condition:
        raise ValueError(message)


def registered_pairs(nodes):
    pairs = {}
    for node in nodes:
        if node["kind"] != "legacy_task":
            continue
        spec = node["spec"]
        for rung in ("historical", RUNG):
            label = f"{spec['dataset']}:{spec['legacy_seed']}:{spec['family']}:{rung}"
            if label not in node["memberships"]:
                continue
            require({k for k, v in spec["corrections"].items() if v} ==
                    ({RUNG} if rung == RUNG else set()), "Unexpected active correction on a paired task")
            key = (spec["dataset"], spec["legacy_seed"], spec["family"])
            both = pairs.setdefault(key, {})
            require(rung not in both, "Duplicate ladder task")
            both[rung] = node["node_id"]
    expected = {(d, s, f) for d in DATASETS for s in SEEDS for f in LEGACY_FAMILIES}
    require(set(pairs) == expected and len({node for pair in pairs.values() for node in pair.values()}) == 2 * len(expected),
            "Missing or aliased historical/favorable family assignment")
    return pairs


def check_cell(original, corrected, canonical, bindings):
    before, after = original.metadata, corrected.metadata
    for key in ("dataset", "legacy_seed", "data_sha256", "feature_names", "adb_feature_names", "matrix_shapes",
                "partition_ordinals_sha256", "privileged_value", "protected_attribute", "target_column",
                "full_data_imputation", "full_data_label_encoder_classes", "training_scaler_mean",
                "training_scaler_scale", "adb_subprocess_sha256"):
        require(before[key] == after[key], f"Label-only correction changed {key}")
    require(before["partition_id"] == bindings["historical"]["partition_id"] and
            after["partition_id"] == bindings[RUNG]["partition_id"], "Unexpected label or group binding")
    source_labels = np.asarray(canonical.metadata["original_labels"], dtype=str)
    per_partition = {}
    for name in PARTITIONS:
        old, new = original.parts[name], corrected.parts[name]
        for field in ("rows", "x", "scaled", "a"):
            left, right = getattr(old, field), getattr(new, field)
            require(left.dtype == right.dtype and left.strides == right.strides and np.array_equal(left, right),
                    f"Historical {name} {field} changed")
        require(np.array_equal(new.y, canonical.labels[new.rows]) and
                np.array_equal(corrected.legacy_labels[name], old.y) and
                np.array_equal(corrected.source_labels[name], source_labels[old.rows]), f"Incorrect {name} outcome coding")
        changed = int(np.count_nonzero(new.y != old.y))
        require(changed == (0 if before["dataset"] == "adult" else len(new.y)),
                f"Unexpected row-wise label change on {name}")
        per_partition[name] = {
            "rows": len(new.rows), "legacy_positive": int(old.y.sum()), "favorable_positive": int(new.y.sum()),
            "changed_labels": changed, "legacy_reference_group_rows": int(new.a.sum()),
            "rows_with_different_controlled_group": int(np.count_nonzero(new.a != canonical.groups[new.rows])),
            "predictors_sha256": _array_hash(new.x), "scaled_predictors_sha256": _array_hash(new.scaled),
        }
    return {"historical_partition_id": before["partition_id"], "favorable_partition_id": after["partition_id"],
            "partition_ordinals_sha256": before["partition_ordinals_sha256"], "partitions": per_partition}


def build_report(archive_path):
    from research.environment import environment_identity
    from scripts.legacy_favorable_labels import ADAPTER_SOURCES, prepare_favorable_labels

    require(sha(PROTOCOL) == PROTOCOL_SHA256 and sha(MANIFEST) == MANIFEST_HASH
            and sha(archive_path) == ARCHIVE_HASH, "Reference protocol, task manifest or archive changed")
    protocol, manifest = read(PROTOCOL), read(MANIFEST)
    env_id = canonical_hash(environment_identity())
    require(env_id == manifest["environment_id"], "Use the bound reference environment for this evidence")
    require(capture_provenance()["code_and_config_sha256"] == manifest["provenance"]["code_and_config_sha256"],
            "Scientific code or dataset specifications differ from the bound manifest")
    pairs = registered_pairs(manifest["nodes"])
    manifest_id = manifest["manifest_id"]
    del manifest
    datasets = {}
    for dataset in DATASETS:
        canonical = load_dataset(dataset)
        cells = {}
        for seed in SEEDS:
            original = prepare_historical(archive_path, dataset, seed)
            corrected = prepare_favorable_labels(archive_path, dataset, seed)
            bindings = protocol["bindings"][f"{dataset}/{seed}"]
            cell = check_cell(original, corrected, canonical, bindings)
            families = {}
            for family in LEGACY_FAMILIES:
                old, new = (resolve_rung(dataset, family, seed, rung) for rung in ("historical", RUNG))
                seed_roles = {k: new[k] for k in ("split_seed", "training_seed", "adb_training_seed", "prediction_seed")}
                require(all(old[k] == v for k, v in seed_roles.items()), "Seed changed at the label-only rung")
                families[family] = {**pairs[dataset, seed, family], "seed_roles": seed_roles}
            cells[str(seed)] = {**cell, "family_tasks": families}
        datasets[dataset] = {"positive_outcome": canonical.metadata["favorable_meaning"],
                             "raw_sha256": canonical.metadata["raw_sha256"], "sources_sha256": canonical.metadata["source_sha256"],
                             "spec_sha256": corrected.metadata["spec_sha256"], "cells": cells}
    source_files = (*ADAPTER_SOURCES, "scripts/check_favorable_labels.py")
    report = {"kind": "track_l_favorable_label_preparation", "schema_version": 1,
              "registry_family_pairs": len(pairs), "dataset_split_pairs": sum(len(d["cells"]) for d in datasets.values()),
              "manifest_id": manifest_id, "manifest_sha256": MANIFEST_HASH, "rung_protocol_sha256": PROTOCOL_SHA256,
              "environment_id": env_id, "archive_sha256": ARCHIVE_HASH, "datasets": datasets,
              "source_files_sha256": {name: sha(ROOT / name) for name in source_files},
              "predictor_fit_calls": 0, "protocol_frozen": False}
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path, help="create a new preparation evidence report")
    action.add_argument("--verify", type=Path, help="rebuild every field of a saved preparation report")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    report = build_report(args.archive)
    if args.output:
        write_new(args.output, report)
    if args.verify:
        require(report == read(args.verify), "Saved preparation evidence differs on replay")
    print(json.dumps({key: report[key] for key in ("report_id", "registry_family_pairs",
                                                   "dataset_split_pairs", "predictor_fit_calls")}))


if __name__ == "__main__":
    main()
