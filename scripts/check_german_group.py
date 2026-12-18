"""Replay the German Credit age correction on the historical rows and verify the other task aliases."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.data import load_dataset, load_spec, read_german_source, read_raw, verify_german_alignment
from research.environment import environment_identity
from research.registry import DATASETS, LEGACY_FAMILIES
from scripts import legacy_separated_rng as separated
from scripts.check_favorable_labels import ARCHIVE, PROTOCOL, PROTOCOL_SHA256, require
from scripts.legacy_accounting import ARCHIVE_HASH, MANIFEST, MANIFEST_HASH
from scripts.legacy_compatibility import PARTITIONS, _array_hash
from scripts.legacy_partition_accounting import SEEDS, _row_digest
from scripts.legacy_rung_protocol import partition_record, resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha, write_new


RUNG = "german_group"
PREVIOUS = ROOT / "docs/phase2/legacy_separated_rng_2026-11-23.json"
PREVIOUS_SHA256 = "4e747338225ef18a3d65cbfc9463d06a9085da20e9244bd53f1f860918152823"


def registered_pairs(nodes, previous):
    """Require an exact identity alias outside German and a distinct new task on German."""
    active = {"favorable_labels", "training_only_preprocessing", separated.single.RUNG, separated.RUNG}
    pairs = {}
    for node in nodes:
        if node["kind"] != "legacy_task":
            continue
        spec = node["spec"]
        ds, seed, family = spec["dataset"], spec["legacy_seed"], spec["family"]
        for rung in (separated.RUNG, RUNG):
            if f"{ds}:{seed}:{family}:{rung}" not in node["memberships"]:
                continue
            correction = {"controlled_german_group"} if ds == "german" and rung == RUNG else set()
            require({k for k, enabled in spec["corrections"].items() if enabled} == active | correction,
                    "Unexpected active corrections in the paired manifest tasks")
            pair = pairs.setdefault((ds, seed, family), {})
            require(rung not in pair, "Duplicate ladder task membership")
            pair[rung] = node["node_id"]
    expected = {(ds, seed, family) for ds in DATASETS for seed in SEEDS for family in LEGACY_FAMILIES}
    require(set(pairs) == expected, "Incomplete registered task coverage")
    previous_ids, new_ids = set(), set()
    for (ds, seed, family), pair in pairs.items():
        require(set(pair) == {separated.RUNG, RUNG}, "Missing paired rung membership")
        old, new = pair[separated.RUNG], pair[RUNG]
        require(old == previous["datasets"][ds][str(seed)]["families"][family]["task_ids"]["after"],
                "Predecessor task differs from separated-RNG evidence")
        previous_ids.add(old)
        if ds == "german":
            new_ids.add(new)
        else:
            require(new == old, "Non-German membership must reuse the separated-RNG task")
    require(len(previous_ids) == len(expected) and len(new_ids) == len(SEEDS)*len(LEGACY_FAMILIES)
            and new_ids.isdisjoint(previous_ids), "Unexpected task identity alias on German")
    return pairs


def check_roles(dataset, seed, family, prepared, prior_roles, protocol):
    old, new = (resolve_rung(dataset, family, seed, rung) for rung in (separated.RUNG, RUNG))
    expected = {**old, "rung": RUNG, "controlled_german_group": True} if dataset == "german" else old
    require(new == expected, "Recipe changed outside the German group definition")
    recorded = protocol["seed_roles_from_rung"][str(seed)][separated.RUNG]
    family_field = "tabnet_training" if family == "TabNet" else "tree_training"
    roles = {k: new[k] for k in separated.SEED_ROLES}
    require(roles == prior_roles == prepared.metadata["rng_seeds"] and
            list(roles.values()) == [recorded[k] for k in ("split", family_field, "adb_training", "ceo_prediction")],
            "Separated RNG role changed at the group correction")
    return roles


def check_predecessor(parent, prior):
    """Bind the reconstructed arrays and metadata to the immutable separated-RNG report."""
    prep = parent.metadata
    require(prep["rung"] == separated.RUNG and parent.prepared_id == canonical_hash(prep) == prior["preparation_id"]
            and all(prep[k] == prior[k] for k in ("partition_id", "fit_state_id", "adb_boundary_id")),
            "Predecessor differs from its published preparation")
    for name in PARTITIONS:
        part = parent.parts[name]
        boundary = prep["adb_boundary"]["partitions"][name]
        expected = {"rows": len(part.rows), "ordinals_sha256": _row_digest(part.rows),
                    "ordinary_predictors_sha256": _array_hash(part.x),
                    "protected_metadata_sha256": _array_hash(part.a.astype(float)),
                    "labels_sha256": _array_hash(part.y.astype(float)),
                    "adb_estimator_sha256": _array_hash(np.column_stack((part.scaled[:, :-1], part.a)))}
        require(expected == prior["partitions"][name] and
                boundary["estimator_sha256"] == expected["adb_estimator_sha256"],
                f"Published separated-RNG {name} inputs differ")


def check_scaler(parent, corrected, train_groups):
    old, new = parent.metadata["fit_state"], corrected.metadata["fit_state"]
    old_scale, scale = old["training_scaler"], new["training_scaler"]
    require(new == {**old, "training_scaler": scale} and scale["n_samples_seen"] == len(train_groups) and
            set(scale) == set(old_scale), "Changed preprocessing outside the train-fitted protected feature")
    mean, variance = train_groups.mean(), train_groups.var()
    sigma = np.sqrt(variance) if variance else 1.0
    for field, expected in (("mean", mean), ("var", variance), ("scale", sigma)):
        require(scale[field][:-1] == old_scale[field][:-1] and
                np.isclose(scale[field][-1], expected, rtol=1e-14, atol=1e-14),
                f"Incorrect training scaler {field}")
    prep = corrected.metadata
    require(scale["mean"] == prep["training_scaler_mean"] and scale["scale"] == prep["training_scaler_scale"],
            "Training scaler metadata disagrees with its fitted state")
    return mean, sigma


def check_partition(name, before, after, ages, mean, sigma, boundary):
    """Use original-CSV row ordinals to test the threshold on every observation."""
    require(np.array_equal(after.rows, before.rows) and np.array_equal(after.y, before.y),
            f"{name} row order or favorable outcome changed")
    part_ages = ages[before.rows]
    old_group, new_group = part_ages >= 25, part_ages > 25
    require(np.array_equal(before.a, old_group) and np.array_equal(after.a, new_group),
            f"Incorrect {name} group membership for the original source ages")
    require(np.array_equal(after.x[:, :-1], before.x[:, :-1]) and
            np.array_equal(after.scaled[:, :-1], before.scaled[:, :-1]) and
            np.array_equal(after.x[:, -1], new_group) and
            np.allclose(after.scaled[:, -1], (new_group - mean) / sigma, rtol=1e-14, atol=1e-14),
            f"Unexpected {name} ordinary predictor or scaled input")
    # The archived ADB worker appends the raw group to the scaled nonprotected columns.
    expected_estimator = np.column_stack((before.scaled[:, :-1], new_group))
    require(boundary["estimator_sha256"] == _array_hash(expected_estimator) and
            boundary["payload_sha256"] == _array_hash(before.scaled[:, :-1]) and
            boundary["protected_metadata_sha256"] == _array_hash(new_group.astype(float)) and
            boundary["labels_sha256"] == _array_hash(before.y.astype(float)),
            f"Unexpected {name} ADB estimator, group metadata or outcome")
    changed = after.rows[before.a != after.a]
    require(np.array_equal(changed, before.rows[part_ages == 25]), f"Unexpected {name} affected rows")
    return {"rows": len(after.rows), "ordinals_sha256": _row_digest(after.rows),
            "age_25_rows": len(changed), "age_25_ordinals_sha256": _row_digest(changed),
            "before_reference": int(old_group.sum()), "after_reference": int(new_group.sum()),
            "before_groups_sha256": _row_digest(before.a), "after_groups_sha256": _row_digest(after.a),
            "ordinary_predictors_sha256": _array_hash(after.x),
            "nonprotected_predictors_sha256": _array_hash(after.x[:, :-1]),
            "favorable_labels_sha256": _row_digest(after.y), **boundary}


def check_german(parent, corrected, source, protocol):
    """Compare two authenticated German preparations to source ages, labels and reviewed split bindings."""
    old, new = parent.metadata, corrected.metadata
    ages = source["age"].astype(int).to_numpy()
    changed = np.flatnonzero(ages == 25)
    groups = ages > 25
    transition = {"previous_reference_rule": "age >= 25", "reference_rule": "age > 25",
                  "source_ages_sha256": _row_digest(ages), "changed_rows": len(changed),
                  "changed_ordinals_sha256": _row_digest(changed)}
    require(corrected.prepared_id == canonical_hash(new) and old["rung"] == separated.RUNG and
            new["rung"] == RUNG and new["dataset"] == old["dataset"] == "german" and
            new["separated_preparation_id"] == parent.prepared_id and new["separated_partition_id"] == old["partition_id"]
            and old["partition_id"] != new["partition_id"] and corrected.adb_script == parent.adb_script and
            new["group_transition"] == transition, "Incorrect group transition or preparation identity")
    permitted = {"rung", "partition_id", "fit_state", "fit_state_id", "training_scaler_mean", "training_scaler_scale",
                 "matrix_sha256", "adb_boundary", "adb_boundary_id"}
    require(all(new.get(k) == v for k, v in old.items() if k not in permitted),
            "Changed predecessor settings outside the group correction")
    _, constructed = separated.single._worker_inputs(corrected)
    require(constructed == new["adb_boundary"] and canonical_hash(constructed) == new["adb_boundary_id"] and
            constructed == {**old["adb_boundary"], "partitions": constructed["partitions"]},
            "ADB boundary layout or identity differs")
    separated.single.training._verify_prepared(corrected)
    indices = {name: part.rows for name, part in parent.parts.items()}
    favorable = (source["source_credit"] == "1").to_numpy()
    bindings = protocol["bindings"][f"german/{old['legacy_seed']}"]
    for rung, metadata, group in ((separated.RUNG, old, ages >= 25), (RUNG, new, groups)):
        rec = partition_record(old["data_sha256"], indices, favorable, group)
        require(bindings[rung] == {"partition_id": rec["partition_id"], "split_seed": old["legacy_seed"],
                                   "split_manifest_id": None} and
                metadata["partition_id"] == rec["partition_id"] and protocol["partitions"][rec["partition_id"]] == rec,
                "Source-derived partition differs from the reviewed historical split binding")
    mean, sigma = check_scaler(parent, corrected, groups[indices["train"]])
    partitions = {}
    for name, rows in indices.items():
        require(np.array_equal(corrected.parts[name].y, favorable[rows]) and
                np.array_equal(corrected.legacy_labels[name], parent.legacy_labels[name]) and
                np.array_equal(corrected.source_labels[name], parent.source_labels[name]) and
                np.array_equal(corrected.legacy_labels[name], 1 - favorable[rows]) and
                np.array_equal(corrected.source_labels[name], (1 - favorable[rows]).astype(str)),
                f"{name} source, historical or favorable outcome differs")
        partitions[name] = check_partition(name, parent.parts[name], corrected.parts[name], ages,
                                          mean, sigma, constructed["partitions"][name])
    require(sum(p["age_25_rows"] for p in partitions.values()) == len(changed),
            "Age-25 count differs across partitions")
    return partitions


def build_report(archive):
    from scripts.legacy_german_group import ADAPTER_SOURCES, apply_german_group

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
    pairs = registered_pairs(manifest["nodes"], previous)
    del manifest
    spec = load_spec("german")
    source, raw = read_german_source(spec), read_raw(spec)
    alignment = verify_german_alignment(raw, source, spec)
    ages = source["age"].astype(int).to_numpy()
    require(alignment["aligned_rows"] == spec["expected_rows"] and np.sum(ages == 25) == 41,
            "Expected 41 distinct age-25 observations on the aligned German source")
    canonical = load_dataset("german")
    datasets = {}
    for ds in DATASETS:
        cells = {}
        for seed in SEEDS:
            parent = separated.prepare_separated_rng(archive, ds, seed)
            current = apply_german_group(parent, canonical) if ds == "german" else apply_german_group(parent)
            prior = previous["datasets"][ds][str(seed)]
            check_predecessor(parent, prior)
            cell = {"separated_preparation_id": parent.prepared_id, "preparation_id": current.prepared_id,
                    "separated_partition_id": parent.metadata["partition_id"], "partition_id": current.metadata["partition_id"]}
            if ds == "german":
                cell["partitions"] = check_german(parent, current, source, protocol)
                cell["fit_state_id"] = current.metadata["fit_state_id"]
                cell["adb_boundary_id"] = current.metadata["adb_boundary_id"]
            else:
                bindings = protocol["bindings"][f"{ds}/{seed}"]
                require(current is parent and bindings[RUNG] == bindings[separated.RUNG] ==
                        {"partition_id": prior["partition_id"], "split_seed": seed, "split_manifest_id": None},
                        "Non-German alias changed its verified preparation or rows")
            cell["families"] = {}
            for family in LEGACY_FAMILIES:
                roles = check_roles(ds, seed, family, current, prior["families"][family]["seed_roles"]["after"], protocol)
                cell["families"][family] = {"task_ids": pairs[ds, seed, family], "seed_roles": roles}
            cells[str(seed)] = cell
        datasets[ds] = cells
    files = {*ADAPTER_SOURCES, "scripts/check_german_group.py", "scripts/check_favorable_labels.py"}
    new_tasks = sum(pair[RUNG] != pair[separated.RUNG] for pair in pairs.values())
    report = {"kind": "track_l_german_group_preparation", "schema_version": 1, "datasets": datasets,
              "german_source": {**alignment, "source_sha256": spec["source_files"][0]["sha256"],
                                "raw_sha256": spec["raw_sha256"], "age_25_ordinals_sha256": _row_digest(np.flatnonzero(ages == 25))},
              "dataset_split_pairs": sum(map(len, datasets.values())), "registered_family_pairs": len(pairs),
              "german_partitions_checked": sum(len(cell["partitions"]) for cell in datasets["german"].values()),
              "new_german_tasks": new_tasks, "reused_tasks": len(pairs) - new_tasks, "predictor_fit_calls": 0,
              "source_files_sha256": {p: sha(ROOT / p) for p in sorted(files)}, "environment_id": environment,
              "manifest_sha256": MANIFEST_HASH, "preceding_evidence_sha256": PREVIOUS_SHA256,
              "archive_sha256": ARCHIVE_HASH, "rung_protocol_sha256": PROTOCOL_SHA256}
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="write a new immutable preparation report")
    mode.add_argument("--verify", type=Path, help="rebuild and compare a saved preparation report")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    report = build_report(args.archive)
    if args.output:
        write_new(args.output, report)
    if args.verify:
        require(report == read(args.verify), "Saved German group evidence differs from replay")
    print(json.dumps({k: report[k] for k in ("report_id", "dataset_split_pairs", "registered_family_pairs",
                                             "german_partitions_checked", "new_german_tasks", "reused_tasks",
                                             "predictor_fit_calls")}))


if __name__ == "__main__":
    main()
