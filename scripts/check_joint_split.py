"""Replay the controlled Track L split manifests, row-level targets and training-only ordinal inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.data import load_dataset, load_spec, read_german_source, read_raw
from research.environment import environment_identity
from research.registry import DATASETS, LEGACY_FAMILIES
from research.splits import FRACTIONS, dataset_fingerprint
from scripts import legacy_german_group as german
from scripts import legacy_separated_rng as separated
from scripts.check_favorable_labels import ARCHIVE, PROTOCOL, PROTOCOL_SHA256, require
from scripts.legacy_accounting import ARCHIVE_HASH, MANIFEST, MANIFEST_HASH
from scripts.legacy_compatibility import PARTITIONS, _array_hash
from scripts.legacy_partition_accounting import SEEDS, _row_digest
from scripts.legacy_rung_protocol import partition_record, resolve_rung
from scripts.legacy_training_audit import _reconstruct
from scripts.run_measured_pilot import ROOT, read, sha, write_new


RUNG = "joint_60_20_20_split"
PREVIOUS = ROOT / "docs/phase2/legacy_german_group_2026-11-23.json"
PREVIOUS_SHA256 = "904c091f9c852919604d2ff5913a027f4355ab6ec550b12242f77ddc94fce03e"


def manifest_assignments(nodes, previous):
    """Resolve each new family assignment and each independently registered controlled split."""
    tasks, preceding_ids, contexts = {}, set(), {}
    for node in nodes:
        spec = node["spec"]
        if node["kind"] == "fit" and 2000 <= spec["split_seed"] < 2005:
            ctx = node["context"]
            key = (ctx["dataset"], spec["split_seed"])
            inputs = {k: ctx[k] for k in ("split_file_sha256", "split_path", "split_manifest_id", "dataset_fingerprint",
                                          "raw_sha256", "source_sha256", "dataset_spec_sha256")}
            require(contexts.setdefault(key, inputs) == inputs, "Inconsistent campaign split binding")
        if node["kind"] != "legacy_task":
            continue
        ds, family, seed = spec["dataset"], spec["family"], spec["legacy_seed"]
        if f"{ds}:{seed}:{family}:{RUNG}" not in node["memberships"]:
            continue
        flags = {"favorable_labels", "training_only_preprocessing", separated.single.RUNG, separated.RUNG, RUNG}
        if ds == "german":
            flags.add("controlled_german_group")
        require({k for k, v in spec["corrections"].items() if v} == flags, "Incorrect cumulative split corrections")
        key = (ds, seed, family)
        require(key not in tasks, "Duplicate joint-split family task")
        old = previous["datasets"][ds][str(seed)]["families"][family]["task_ids"][german.RUNG]
        tasks[key] = {german.RUNG: old, RUNG: node["node_id"]}
        preceding_ids.add(old)
    expected = {(d, s, f) for d in DATASETS for s in SEEDS for f in LEGACY_FAMILIES}
    new_ids = {v[RUNG] for v in tasks.values()}
    require(set(tasks) == expected and len(new_ids) == len(preceding_ids) == len(expected)
            and new_ids.isdisjoint(preceding_ids), "Missing or aliased joint-split family assignments")
    require(set(contexts) == {(ds, 2000 + s - 42) for ds in DATASETS for s in SEEDS}, "Missing controlled split file")
    return tasks, contexts


def check_roles(ds, seed, family, current, prior, protocol):
    old, new = (resolve_rung(ds, family, seed, rung) for rung in (german.RUNG, RUNG))
    split_seed = 2000 + seed - 42
    require(new == {**old, "rung": RUNG, "split_seed": split_seed, "partition_mode": "controlled_manifest"},
            "Recipe changed outside the controlled split")
    roles = {k: new[k] for k in separated.SEED_ROLES}
    approved = protocol["seed_roles_from_rung"][str(seed)][RUNG]
    family_field = "tabnet_training" if family == "TabNet" else "tree_training"
    require(roles == current == {**prior, "split_seed": split_seed} and
            [roles[k] for k in separated.SEED_ROLES] ==
            [approved[k] for k in ("split", family_field, "adb_training", "ceo_prediction")],
            "Changed model or prediction seed, or incorrect split seed")
    return roles


def source_vectors(data, spec):
    """Derive favorable, archived and group arrays from the authenticated source columns in CSV order."""
    raw = read_raw(spec)
    target = raw[spec["target"]["column"]].str.strip().to_numpy(dtype=str)
    favorable = np.isin(target, spec["target"]["favorable_values"]).astype(int)
    legacy_y = favorable if data.dataset_id == "adult" else 1 - favorable
    original_group = raw[spec["protected"]["column"]].str.strip()
    if data.dataset_id == "german":
        source = read_german_source(spec)
        ages = source["age"].astype(int).to_numpy()
        require(source[spec["feature_columns"]].equals(raw[spec["feature_columns"]]) and
                np.array_equal((source["source_credit"] == "1").to_numpy(), favorable) and
                np.array_equal(original_group.astype(int), ages >= 25), "German ages or outcomes are misaligned")
        groups = (ages > 25).astype(int)
    else:
        groups = original_group.isin(spec["protected"]["reference_values"]).to_numpy(dtype=int)
    ids = [f"{data.dataset_id}:{spec['raw_sha256'][:12]}:{i:06d}" for i in range(len(raw))]
    require(np.array_equal(data.sample_ids, ids) and np.array_equal(data.labels, favorable)
            and np.array_equal(data.groups, groups) and np.array_equal(data.metadata["original_labels"], target),
            "Canonical IDs, outcomes or groups differ from the aligned raw source")
    return {"source_label": target, "legacy_y": legacy_y, "y": favorable, "a": groups}


def check_split_rows(parts, split, data, vectors):
    """Verify order, source vectors, entity exclusivity, all joint strata and recorded rounding."""
    indices = {}
    seen_entities = set()
    evidence = {}
    strata = 2 * vectors["a"] + vectors["y"]
    total = np.bincount(strata, minlength=4)
    n = len(data.sample_ids)
    require(set(split["partitions"]) == set(parts) == set(PARTITIONS) and split["target_fractions"] == FRACTIONS,
            "Split partition inventory or target fractions differ")
    for name in PARTITIONS:
        rec, part = split["partitions"][name], parts[name]
        rows = np.asarray(part.rows)
        require(rows.ndim == 1 and rows.dtype.kind in "iu" and len(rows) and np.all((rows >= 0) & (rows < n)),
                f"Invalid {name} ordinals")
        require(np.array_equal(data.sample_ids[rows], rec["sample_ids"]), f"Different {name} manifest row order")
        indices[name] = rows
        require(np.array_equal(part.a, vectors["a"][rows]) and np.array_equal(part.y, vectors["y"][rows]),
                f"Different {name} source outcome or group")
        entities = set(data.entity_ids[rows])
        require(seen_entities.isdisjoint(entities), "An entity crosses partition boundaries")
        seen_entities.update(entities)
        counts = np.bincount(strata[rows], minlength=4)
        support = {f"group_{i//2}_label_{i%2}": int(count) for i, count in enumerate(counts)}
        fraction = FRACTIONS[name]
        deviations = {k: count - fraction * int(total[i]) for i, (k, count) in enumerate(support.items())}
        require(np.all(counts > 0) and rec["group_label_counts"] == support and
                rec["stratum_count_deviations_from_target"] == deviations, f"{name} joint support differs")
        require(rec["row_count"] == len(rows) and rec["entity_count"] == len(entities) and
                rec["row_fraction"] == len(rows)/n and rec["row_count_deviation_from_target"] == len(rows)-fraction*n,
                f"Incorrect {name} row or entity accounting")
        evidence[name] = {"rows": len(rows), "entities": len(entities), "group_label_counts": support,
                          "ordinals_sha256": _row_digest(rows), "row_count_deviation_from_target": rec["row_count_deviation_from_target"],
                          "row_fraction": rec["row_fraction"]}
    require(np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(n)),
            "Controlled partitions must cover every source row exactly once")
    grouped = len(seen_entities) < n
    method = "stratified_group_kfold_5_fixed_fold_allocation" if grouped else "joint_stratified_shuffle_60_20_20"
    require(split["entity_blocking_used"] == grouped and split["method"] == method,
            "Split method differs from source entity structure")
    return indices, evidence


def check_training(prepared, data, spec, indices, vectors):
    """Recompute ordinal transforms from raw training rows and inspect the actual archived ADB builder."""
    new = prepared.metadata
    names = [*spec["feature_columns"], spec["protected"]["column"]]
    require(new["feature_names"] == names and new["protected_attribute"] == names[-1],
            "Feature order or protected column changed")
    state, diagnostics, x, scaled = _reconstruct(data.frame, indices, vectors["a"], names, spec)
    require(new["fit_state"] == state and new["fit_state_id"] == canonical_hash(state) and
            new["partition_diagnostics"] == diagnostics and new["training_scaler_mean"] == state["training_scaler"]["mean"]
            and new["training_scaler_scale"] == state["training_scaler"]["scale"],
            "Ordinal preprocessing differs from an independent fit on the new training rows")
    _, actual = separated.single._worker_inputs(prepared)
    require(actual == new["adb_boundary"] and canonical_hash(actual) == new["adb_boundary_id"],
            "Archived ADB worker boundary differs")
    result = {}
    for name in PARTITIONS:
        part, rows = prepared.parts[name], indices[name]
        require(np.array_equal(prepared.legacy_labels[name], vectors["legacy_y"][rows]) and
                np.array_equal(prepared.source_labels[name], vectors["source_label"][rows]), f"Incorrect {name} source labels")
        hashes = {"x": _array_hash(x[name]), "scaled": _array_hash(scaled[name])}
        require(new["matrix_sha256"][name] == hashes and new["matrix_shapes"][name] == list(x[name].shape) and
                hashes == {"x": _array_hash(part.x), "scaled": _array_hash(part.scaled)},
                f"{name} matrices differ from new training state")
        adb = actual["partitions"][name]
        estimator = np.column_stack((scaled[name][:, :-1], vectors["a"][rows]))
        require(adb["estimator_sha256"] == _array_hash(estimator) and adb["payload_sha256"] == _array_hash(scaled[name][:, :-1])
                and adb["protected_metadata_sha256"] == _array_hash(vectors["a"][rows].astype(float))
                and adb["labels_sha256"] == _array_hash(vectors["y"][rows].astype(float)), f"{name} ADB inputs differ")
        result[name] = {"matrix_sha256": hashes, "adb_estimator_sha256": adb["estimator_sha256"],
                        "source_label_sha256": _array_hash(prepared.source_labels[name]),
                        "legacy_y_sha256": _row_digest(prepared.legacy_labels[name]), "a_sha256": _row_digest(part.a),
                        "y_sha256": _row_digest(part.y)}
    return result


def check_cell(parent, prepared, prior, split, data, spec, vectors, protocol):
    old, new = parent.metadata, prepared.metadata
    key = f"{old['dataset']}/{old['legacy_seed']}"
    bindings = protocol["bindings"][key]
    require(old["rung"] == (german.RUNG if data.dataset_id == "german" else separated.RUNG) and
            parent.prepared_id == canonical_hash(old) == prior["preparation_id"] and
            old["partition_id"] == prior["partition_id"] == bindings[german.RUNG]["partition_id"],
            "Predecessor differs from reviewed German-group rung or alias")
    require(new["rung"] == RUNG and new["previous_rung"] == old["rung"] and new["previous_partition_id"] == old["partition_id"]
            and new["previous_preparation_id"] == parent.prepared_id and prepared.prepared_id == canonical_hash(new) and
            new["legacy_seed"] == old["legacy_seed"] and new["dataset"] == data.dataset_id and prepared.adb_script == parent.adb_script,
            "Joint preparation differs from its predecessor lineage")
    indices, parts = check_split_rows(prepared.parts, split, data, vectors)
    record = partition_record(spec["raw_sha256"], indices, vectors["y"], vectors["a"])
    pid = record["partition_id"]
    require(pid != old["partition_id"] and pid == new["partition_id"] and
            record["partition_ordinals_sha256"] == new["partition_ordinals_sha256"] and
            new["partition_rows"] == {name: len(rows) for name, rows in indices.items()} and
            split["split_seed"] == new["split_seed"] == 2000 + old["legacy_seed"] - 42 and
            split["manifest_id"] == new["split_manifest_id"] and
            bindings[RUNG] == {"partition_id": pid, "split_seed": split["split_seed"], "split_manifest_id": split["manifest_id"]}
            and protocol["partitions"][pid] == record, "Partition identity differs from the reviewed controlled binding")
    fitted = check_training(prepared, data, spec, indices, vectors)
    for name in PARTITIONS:
        parts[name].update(fitted[name])
        parts[name]["rows_retained_from_previous_partition"] = len(np.intersect1d(indices[name], parent.parts[name].rows))
    return {"previous_rung": old["rung"], "previous_preparation_id": parent.prepared_id, "previous_partition_id": old["partition_id"],
            "preparation_id": prepared.prepared_id, "partition_id": pid, "fit_state_id": new["fit_state_id"],
            "adb_boundary_id": new["adb_boundary_id"], "split_seed": new["split_seed"], "split_manifest_id": split["manifest_id"],
            "method": split["method"], "entity_blocking_used": split["entity_blocking_used"], "partitions": parts}


def build_report(archive):
    from scripts.legacy_joint_split import ADAPTER_SOURCES, apply_joint_split

    for path, digest in ((PREVIOUS, PREVIOUS_SHA256), (archive, ARCHIVE_HASH), (MANIFEST, MANIFEST_HASH),
                         (PROTOCOL, PROTOCOL_SHA256)):
        require(sha(path) == digest, f"Bound input differs: {path}")
    previous, manifest, protocol = read(PREVIOUS), read(MANIFEST), read(PROTOCOL)
    require(all(sha(ROOT / p) == h for p, h in previous["source_files_sha256"].items()), "Predecessor source differs")
    env = canonical_hash(environment_identity())
    require(env == manifest["environment_id"] and
            capture_provenance()["code_and_config_sha256"] == manifest["provenance"]["code_and_config_sha256"],
            "Different reference environment or scientific sources")
    tasks, contexts = manifest_assignments(manifest["nodes"], previous)
    del manifest
    datasets = {}
    for ds in DATASETS:
        data, spec = load_dataset(ds), load_spec(ds)
        vectors = source_vectors(data, spec)
        fp = dataset_fingerprint(data)
        cells = {}
        for seed in SEEDS:
            prior = previous["datasets"][ds][str(seed)]
            ctx = contexts[ds, 2000 + seed - 42]
            path = ROOT / ctx["split_path"]
            require(sha(path) == ctx["split_file_sha256"] and ctx["dataset_fingerprint"] == fp and
                    ctx["dataset_spec_sha256"] == data.metadata["spec_sha256"] and
                    ctx["source_sha256"] == data.metadata["source_sha256"] and ctx["raw_sha256"] == spec["raw_sha256"],
                    "Controlled file, prepared data or source differs from the bound campaign")
            split = read(path)
            require(split["manifest_id"] == ctx["split_manifest_id"] ==
                    canonical_hash({k: v for k, v in split.items() if k != "manifest_id"}) and
                    split["dataset_fingerprint"] == fp and split["dataset_id"] == ds, "Split manifest identity differs")
            parent = german.prepare_german_group(archive, ds, seed)
            current = apply_joint_split(parent, data, spec, split)
            cell = check_cell(parent, current, prior, split, data, spec, vectors, protocol)
            cell.update(split_file_sha256=ctx["split_file_sha256"], split_path=ctx["split_path"], dataset_fingerprint=fp)
            cell["families"] = {}
            for family in LEGACY_FAMILIES:
                roles = check_roles(ds, seed, family, current.metadata["rng_seeds"], prior["families"][family]["seed_roles"], protocol)
                cell["families"][family] = {"task_ids": tasks[ds, seed, family], "seed_roles": roles}
            cells[str(seed)] = cell
        datasets[ds] = cells
    files = {*ADAPTER_SOURCES, "scripts/legacy_training_audit.py", "scripts/legacy_pilot_audit.py",
             "scripts/check_favorable_labels.py", "scripts/check_joint_split.py"}
    report = {"kind": "track_l_joint_split_preparation", "schema_version": 1, "datasets": datasets,
              "dataset_split_pairs": sum(map(len, datasets.values())), "registered_family_pairs": len(tasks),
              "partitions_checked": sum(len(cell["partitions"]) for cells in datasets.values() for cell in cells.values()),
              "predictor_fit_calls": 0, "source_files_sha256": {p: sha(ROOT / p) for p in sorted(files)},
              "manifest_sha256": MANIFEST_HASH, "preceding_evidence_sha256": PREVIOUS_SHA256, "environment_id": env,
              "archive_sha256": ARCHIVE_HASH, "rung_protocol_sha256": PROTOCOL_SHA256}
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="write a new immutable preparation report")
    mode.add_argument("--verify", type=Path, help="replay a saved preparation report")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    report = build_report(args.archive)
    if args.output:
        write_new(args.output, report)
    if args.verify:
        require(read(args.verify) == report, "Saved joint-split evidence differs from replay")
    print(json.dumps({k: report[k] for k in ("report_id", "dataset_split_pairs", "registered_family_pairs",
                                             "partitions_checked", "predictor_fit_calls")}))


if __name__ == "__main__":
    main()
