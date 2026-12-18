"""Verify separated seed assignments and unchanged Track L inputs without fitting predictors."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.environment import environment_identity
from research.registry import DATASETS, LEGACY_FAMILIES
from scripts import legacy_single_protected as single
from scripts.check_favorable_labels import ARCHIVE, PROTOCOL, PROTOCOL_SHA256, require
from scripts.legacy_accounting import ARCHIVE_HASH, MANIFEST, MANIFEST_HASH
from scripts.legacy_compatibility import PARTITIONS, _array_hash
from scripts.legacy_partition_accounting import SEEDS, _row_digest
from scripts.legacy_rung_protocol import resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha, write_new


RUNG = "separated_rng"
PREVIOUS = ROOT / "docs/phase2/legacy_single_protected_2026-11-23.json"
PREVIOUS_SHA256 = "afb859de7b92f3aedd14ba55e725e7bc2abfff674249a6c73d336e2abf9c1268"
ROLES = ("split_seed", "training_seed", "adb_training_seed", "prediction_seed")


def verify_roles(dataset, family, seed, assigned, protocol_roles):
    """Cross-check the adapter against the published assignment and the earlier rung."""
    old = resolve_rung(dataset, family, seed, single.RUNG)
    current = resolve_rung(dataset, family, seed, RUNG)
    expected = dict(zip(ROLES, (seed, 1000 + seed - 42, 1000 + seed - 42, 3000)))
    require(assigned == expected and all(type(value) is int for value in assigned.values()),
            "Prepared seed roles differ from the five matched assignments")
    require(current == {**old, **expected, "rung": RUNG}, "Resolution changed outside the declared RNG roles")
    family_field = "tabnet_training" if family == "TabNet" else "tree_training"
    before_after = {}
    for label, role_set, recipe in (("before", "historical", old), ("after", RUNG, current)):
        recorded = protocol_roles[role_set]
        roles = {k: recipe[k] for k in ROLES}
        require(tuple(roles.values()) == tuple(recorded[k] for k in
                ("split", family_field, "adb_training", "ceo_prediction")), "Seed roles differ from reviewed protocol")
        before_after[label] = roles
    return before_after


def registered_pairs(manifest, previous):
    pairs = {}
    for node in manifest["nodes"]:
        if node["kind"] != "legacy_task":
            continue
        spec = node["spec"]
        ds, seed, family = spec["dataset"], spec["legacy_seed"], spec["family"]
        if f"{ds}:{seed}:{family}:{RUNG}" not in node["memberships"]:
            continue
        active = {k for k, enabled in spec["corrections"].items() if enabled}
        require(active == {"favorable_labels", "training_only_preprocessing", single.RUNG, RUNG},
                "Unexpected cumulative correction on the separated-RNG task")
        old = previous["datasets"][ds][str(seed)]["registered_tasks"][family]
        key = (ds, seed, family)
        require(key not in pairs, "Duplicate separated-RNG task")
        pairs[key] = {"before": old, "after": node["node_id"]}
    expected = {(ds, s, f) for ds in DATASETS for s in SEEDS for f in LEGACY_FAMILIES}
    require(set(pairs) == expected and len({v for pair in pairs.values() for v in pair.values()}) == 2 * len(expected),
            "Missing or aliased input/output task identity")
    return pairs


def check_inputs(parent, current, preceding_cell, protocol):
    old, new = parent.metadata, current.metadata
    require(old["rung"] == single.RUNG and new == {**old, "rung": RUNG,
            "single_preparation_id": canonical_hash(old), "rng_seeds": new["rng_seeds"]},
            "Inputs or metadata changed outside the RNG correction")
    require(parent.prepared_id == canonical_hash(old) and current.prepared_id == canonical_hash(new) and
            current.adb_script == parent.adb_script, "Preparation or archived worker identity differs")
    for key in ("partition_id", "fit_state_id", "adb_boundary_id"):
        require(new[key] == preceding_cell[key], f"Different preceding {key}")
    require(new["feature_names"] == preceding_cell["source_features"] and
            new["adb_feature_names"] == preceding_cell["adb_feature_names"], "Different feature order")
    ds, seed, pid = new["dataset"], new["legacy_seed"], new["partition_id"]
    bindings = protocol["bindings"][f"{ds}/{seed}"]
    require(bindings[single.RUNG] == bindings[RUNG] == {"partition_id": pid, "split_seed": seed, "split_manifest_id": None},
            "A new split or protected-group definition was introduced")
    single.training._verify_prepared(current)
    _, boundary = single._worker_inputs(current)
    require(boundary == new["adb_boundary"] and canonical_hash(boundary) == preceding_cell["adb_boundary_id"],
            "Changed AIF360 input boundary")
    record = protocol["partitions"][pid]
    evidence = {}
    for name in PARTITIONS:
        part = current.parts[name]
        saved = preceding_cell["partitions"][name]
        constructed = boundary["partitions"][name]
        require(all(saved[k] == v for k, v in constructed.items()), f"{name} ADB input differs from preceding evidence")
        ordinary, ordinals = _array_hash(part.x), _row_digest(part.rows)
        require(ordinary == saved["ordinary_predictors_sha256"] and
                ordinals == saved["ordinals_sha256"] == record["partition_ordinals_sha256"][name] and
                record["ordered_labels_and_groups"][name] == {"a_sha256": _row_digest(part.a), "y_sha256": _row_digest(part.y)},
                f"{name} ordinary inputs, row order, outcomes or protected groups changed")
        for field in ("source_labels", "legacy_labels"):
            require(np.array_equal(getattr(current, field)[name], getattr(parent, field)[name]),
                    f"{name} original source targets changed")
        evidence[name] = {"rows": len(part.rows), "ordinals_sha256": ordinals, "ordinary_predictors_sha256": ordinary,
                          "adb_estimator_sha256": constructed["estimator_sha256"],
                          "protected_metadata_sha256": constructed["protected_metadata_sha256"],
                          "labels_sha256": constructed["labels_sha256"]}
    return evidence


def build_report(archive):
    from scripts.legacy_separated_rng import ADAPTER_SOURCES, apply_separated_rng

    for path, digest in ((PREVIOUS, PREVIOUS_SHA256), (archive, ARCHIVE_HASH), (MANIFEST, MANIFEST_HASH),
                         (PROTOCOL, PROTOCOL_SHA256)):
        require(sha(path) == digest, f"Bound input differs: {path}")
    previous, manifest, protocol = read(PREVIOUS), read(MANIFEST), read(PROTOCOL)
    require(all(sha(ROOT / p) == digest for p, digest in previous["source_files_sha256"].items()),
            "Preceding-rung implementation differs")
    environment = canonical_hash(environment_identity())
    require(environment == manifest["environment_id"] and
            capture_provenance()["code_and_config_sha256"] == manifest["provenance"]["code_and_config_sha256"],
            "Different reference environment or scientific sources")
    pairs = registered_pairs(manifest, previous)
    del manifest
    datasets = {}
    for ds in DATASETS:
        cells = {}
        for seed in SEEDS:
            parent = single.prepare_single_protected(archive, ds, seed)
            prepared = apply_separated_rng(parent)
            partitions = check_inputs(parent, prepared, previous["datasets"][ds][str(seed)], protocol)
            prep = prepared.metadata
            families = {}
            for family in LEGACY_FAMILIES:
                roles = verify_roles(ds, family, seed, prep["rng_seeds"], protocol["seed_roles_from_rung"][str(seed)])
                families[family] = {"task_ids": pairs[ds, seed, family], "seed_roles": roles}
            cells[str(seed)] = {"partition_id": prep["partition_id"], "fit_state_id": prep["fit_state_id"],
                                "adb_boundary_id": prep["adb_boundary_id"], "preparation_id": prepared.prepared_id,
                                "single_preparation_id": parent.prepared_id, "partitions": partitions, "families": families}
        datasets[ds] = cells
    files = {*ADAPTER_SOURCES, "scripts/check_separated_rng.py", "scripts/check_favorable_labels.py",
             "scripts/legacy_pilot_audit.py"}
    report = {"kind": "track_l_separated_rng_preparation", "schema_version": 1, "datasets": datasets,
              "dataset_split_pairs": sum(map(len, datasets.values())), "registered_family_pairs": len(pairs),
              "partitions_checked": sum(len(c["partitions"]) for cells in datasets.values() for c in cells.values()),
              "source_files_sha256": {p: sha(ROOT / p) for p in sorted(files)}, "environment_id": environment,
              "manifest_sha256": MANIFEST_HASH, "preceding_evidence_sha256": PREVIOUS_SHA256,
              "archive_sha256": ARCHIVE_HASH, "rung_protocol_sha256": PROTOCOL_SHA256, "predictor_fit_calls": 0}
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="write a new preparation report")
    mode.add_argument("--verify", type=Path, help="rebuild a saved preparation report")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    report = build_report(args.archive)
    if args.output:
        write_new(args.output, report)
    if args.verify:
        require(read(args.verify) == report, "Separated-RNG evidence differs on replay")
    print(json.dumps({k: report[k] for k in ("report_id", "dataset_split_pairs", "registered_family_pairs",
                                             "partitions_checked", "predictor_fit_calls")}))


if __name__ == "__main__":
    main()
