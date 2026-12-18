"""Verify the final Track L one-hot correction on the joint rung's reviewed partitions."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash, capture_provenance
from research.data import load_dataset, load_spec
from research.environment import environment_identity
from research.registry import DATASETS, LEGACY_FAMILIES
from research.splits import dataset_fingerprint
from scripts import check_joint_split as split_check
from scripts import legacy_german_group as german
from scripts import legacy_joint_split as joint
from scripts.check_favorable_labels import ARCHIVE, PROTOCOL, PROTOCOL_SHA256, require
from scripts.legacy_accounting import ARCHIVE_HASH, MANIFEST, MANIFEST_HASH
from scripts.legacy_compatibility import PARTITIONS, _array_hash
from scripts.legacy_partition_accounting import SEEDS, _row_digest
from scripts.legacy_rung_protocol import partition_record, resolve_rung
from scripts.legacy_training_audit import _reconstruct
from scripts.run_measured_pilot import ROOT, read, sha, write_new


RUNG = "onehot"
PREVIOUS = ROOT / "docs/phase2/legacy_joint_split_2026-11-23.json"
PREVIOUS_SHA256 = "c98cf6d43f0994bf0810f64a175264224c836dc96c9dfdb74437e9de9c4ab7b6"


def registered_pairs(nodes, previous):
    """Require 80 distinct final tasks and verify each adds exactly the encoding correction."""
    pairs = {}
    for node in nodes:
        if node["kind"] != "legacy_task":
            continue
        spec = node["spec"]
        ds, seed, family = spec["dataset"], spec["legacy_seed"], spec["family"]
        for rung in (joint.RUNG, RUNG):
            if f"{ds}:{seed}:{family}:{rung}" not in node["memberships"]:
                continue
            key = (ds, seed, family)
            flags = {"favorable_labels", "training_only_preprocessing", "single_protected_and_truthful_labels",
                     "separated_rng", joint.RUNG}
            if ds == "german":
                flags.add("controlled_german_group")
            if rung == RUNG:
                flags.add(RUNG)
            require({k for k, v in spec["corrections"].items() if v} == flags, "Incorrect final ladder correction flags")
            pair = pairs.setdefault(key, {})
            require(rung not in pair, "Duplicate family task membership")
            pair[rung] = node["node_id"]
    expected = {(d, s, f) for d in DATASETS for s in SEEDS for f in LEGACY_FAMILIES}
    require(set(pairs) == expected and all(set(p) == {joint.RUNG, RUNG} for p in pairs.values()) and
            len({node_id for p in pairs.values() for node_id in p.values()}) == 2 * len(expected),
            "Incomplete or aliased final family assignments")
    for (ds, seed, family), pair in pairs.items():
        before = previous["datasets"][ds][str(seed)]["families"][family]["task_ids"][joint.RUNG]
        require(before == pair[joint.RUNG], "Predecessor family assignment differs from joint evidence")
    return pairs


def check_roles(ds, family, seed, prepared_roles, prior_roles, protocol):
    before, after = (resolve_rung(ds, family, seed, rung) for rung in (joint.RUNG, RUNG))
    roles = {k: after[k] for k in joint.rng.SEED_ROLES}
    published = protocol["seed_roles_from_rung"][str(seed)][joint.RUNG]
    training = "tabnet_training" if family == "TabNet" else "tree_training"
    require(after == {**before, "rung": RUNG} and roles == prepared_roles == prior_roles and
            [roles[k] for k in joint.rng.SEED_ROLES] == [published[k] for k in ("split", training, "adb_training", "ceo_prediction")],
            "Split, model, ADB or CEO RNG role changed at the encoding correction")
    return roles


def expand_ordinal(ordinal, names, vocab):
    """Expand every categorical code in source-column order, using comparisons independent of OneHotEncoder."""
    expanded_names, blocks, pieces = [], {}, []
    for col, feature in enumerate(names):
        column = ordinal[:, col:col+1]
        if feature in vocab:
            start = len(expanded_names)
            levels = vocab[feature]
            expanded_names.extend(f"categorical__{feature}_{level}" for level in levels)
            blocks[feature] = {"start": start, "stop": len(expanded_names)}
            pieces.append(column == np.arange(len(levels)))
        else:
            expanded_names.append(feature)
            pieces.append(column)
    require(len(set(expanded_names)) == len(expanded_names), "One-hot feature names collide")
    return np.asfortranarray(np.column_stack(pieces), dtype=np.float64), expanded_names, blocks


def check_inputs(parent, current, data, spec, indices, vectors, prior):
    """Recompute imputation and category codes on training rows, then independently build every indicator."""
    old, new = parent.metadata, current.metadata
    names = [*spec["feature_columns"], spec["protected"]["column"]]
    ordinal_state, diagnostics, ordinal, scaled_ordinal = _reconstruct(data.frame, indices, vectors["a"], names, spec)
    require(old["fit_state"] == ordinal_state and old["fit_state_id"] == prior["fit_state_id"] == canonical_hash(ordinal_state)
            and old["partition_diagnostics"] == new["partition_diagnostics"] == diagnostics,
            "Training medians, modes, ordinal vocabulary or held-out counts differ from the joint predecessor")
    require(new["source_feature_names"] == old["feature_names"] == names and
            all(k not in spec["feature_columns"] for k in spec["protected_source_columns"]),
            "Predecessor feature order or protected source column differs")
    vocab = ordinal_state["ordinal_categories"]
    matrices = {}
    for p in PARTITIONS:
        matrices[p], columns, blocks = expand_ordinal(ordinal[p], names, vocab)
        before = prior["partitions"][p]
        require(before["matrix_sha256"] == {"x": _array_hash(ordinal[p]), "scaled": _array_hash(scaled_ordinal[p])}
                == {"x": _array_hash(parent.parts[p].x), "scaled": _array_hash(parent.parts[p].scaled)}
                and before["adb_estimator_sha256"] == old["adb_boundary"]["partitions"][p]["estimator_sha256"],
                f"{p} ordinal matrices differ from the immutable predecessor evidence")
    scaler = StandardScaler().fit(matrices["train"])
    moments = {"mean": scaler.mean_.tolist(), "var": scaler.var_.tolist(), "scale": scaler.scale_.tolist(),
               "n_samples_seen": int(scaler.n_samples_seen_)}
    state = {k: v for k, v in ordinal_state.items() if k not in ("ordinal_categories", "unknown_value")}
    state.update(encoding=RUNG, onehot_categories=vocab, unknown_encoding="all_zero", onehot_blocks=blocks,
                 feature_names=columns, training_scaler=moments)
    require(new["fit_state"] == state and new["fit_state_id"] == canonical_hash(state) and
            new["training_scaler_mean"] == moments["mean"] and new["training_scaler_scale"] == moments["scale"],
            "One-hot vocabulary, imputation, expanded column layout or training scaler differs")
    require(new["feature_names"] == columns and columns[-1] == new["protected_attribute"] and
            columns.count(new["protected_attribute"]) == 1, "Expanded predictors must end in the single raw protected attribute")
    _, actual = joint.rng.single._worker_inputs(current)
    require(actual == new["adb_boundary"] and canonical_hash(actual) == new["adb_boundary_id"] and
            actual["estimator_feature_names"] == new["adb_feature_names"] and len(actual["estimator_feature_names"]) == len(columns)
            and actual["protected_feature_index"] == len(columns)-1, "Archived ADB estimator layout differs")
    result = {}
    for p, rows in indices.items():
        part = current.parts[p]
        truth = {"y": part.y, "a": part.a, "legacy_y": current.legacy_labels[p], "source_label": current.source_labels[p]}
        for field, value in truth.items():
            digest = _array_hash(value) if field == "source_label" else _row_digest(value)
            require(np.array_equal(value, vectors[field][rows]) and digest == prior["partitions"][p][field + "_sha256"],
                    f"Incorrect {p} {field} on joint rows")
        expanded = matrices[p]
        scaled = scaler.transform(expanded)
        hashes = {"x": _array_hash(expanded), "scaled": _array_hash(scaled)}
        require(hashes == {"x": _array_hash(part.x), "scaled": _array_hash(part.scaled)} == new["matrix_sha256"][p] and
                new["matrix_shapes"][p] == list(expanded.shape), f"{p} one-hot or scaled matrix differs from independent replay")
        boundary = actual["partitions"][p]
        payload = scaled[:, :-1]
        estimator = np.column_stack((payload, vectors["a"][rows]))
        require(boundary["payload_sha256"] == _array_hash(payload) and boundary["estimator_sha256"] == _array_hash(estimator)
                and boundary["protected_metadata_sha256"] == _array_hash(vectors["a"][rows].astype(float)) and
                boundary["labels_sha256"] == _array_hash(vectors["y"][rows].astype(float)),
                f"{p} protected column, ADB payload, estimator or metadata differs")
        unknowns = {}
        for name, offsets in blocks.items():
            # Missing values were imputed with the training mode and therefore retain one active indicator.
            mask = ordinal[p][:, names.index(name)] == -1
            active = np.sum(part.x[:, offsets["start"]:offsets["stop"]], axis=1)
            require(np.array_equal(active, (~mask).astype(float)) and int(mask.sum()) == diagnostics[p]["unknown_category_counts"][name],
                    f"{p} unknown-category block differs for {name}")
            if mask.any():
                unknown_rows = rows[mask]
                unknowns[name] = {"values": sorted(set(data.frame[name].iloc[unknown_rows].astype(str))),
                                  "source_ordinals_sha256": _row_digest(unknown_rows)}
        counts = diagnostics[p]["unknown_category_counts"]
        result[p] = {"rows": len(rows), "ordinals_sha256": _row_digest(rows), "matrix_shape": list(expanded.shape),
                     "matrix_sha256": hashes, "adb_payload_sha256": boundary["payload_sha256"],
                     "adb_estimator_sha256": boundary["estimator_sha256"],
                     "protected_metadata_sha256": boundary["protected_metadata_sha256"], "labels_sha256": boundary["labels_sha256"],
                     "unknown_category_counts": counts, "unknown_category_cells": sum(counts.values()), "unknowns": unknowns}
    return {"ordinal_width": len(names), "onehot_width": len(columns), "feature_names": columns,
            "onehot_blocks": blocks, "onehot_categories": vocab, "partitions": result,
            "fit_state_id": new["fit_state_id"], "adb_boundary_id": new["adb_boundary_id"]}


def check_cell(parent, current, prior, split, data, spec, vectors, protocol):
    old, new = parent.metadata, current.metadata
    require(old["rung"] == joint.RUNG and new["rung"] == RUNG and new["previous_rung"] == joint.RUNG and
            parent.prepared_id == new["previous_preparation_id"] == canonical_hash(old) == prior["preparation_id"] and
            current.prepared_id == canonical_hash(new) and current.adb_script == parent.adb_script and
            old["adb_boundary_id"] == prior["adb_boundary_id"], "Joint predecessor or one-hot preparation identity differs")
    ds, seed = data.dataset_id, old["legacy_seed"]
    bindings = protocol["bindings"][f"{ds}/{seed}"]
    indices, rows_report = split_check.check_split_rows(current.parts, split, data, vectors)
    record = partition_record(spec["raw_sha256"], indices, vectors["y"], vectors["a"])
    pid = record["partition_id"]
    require(bindings[RUNG] == bindings[joint.RUNG] ==
            {"partition_id": pid, "split_seed": split["split_seed"], "split_manifest_id": split["manifest_id"]} and
            pid == new["previous_partition_id"] == new["partition_id"] == old["partition_id"] == prior["partition_id"] and
            protocol["partitions"][pid] == record and new["split_manifest_id"] == old["split_manifest_id"] == split["manifest_id"]
            == prior["split_manifest_id"] and new["split_seed"] == old["split_seed"] == split["split_seed"] == prior["split_seed"],
            "One-hot correction changed the controlled partition")
    for p, rows in indices.items():
        require(np.array_equal(rows, parent.parts[p].rows) and rows_report[p]["ordinals_sha256"] == prior["partitions"][p]["ordinals_sha256"],
                f"Different ordered {p} rows")
    require(all(new[k] == old[k] for k in ("dataset", "legacy_seed", "rng_seeds", "target_mapping", "partition_rows",
                "partition_ordinals_sha256", "data_sha256", "source_sha256", "rung_protocol_sha256", "protected_attribute",
                "adb_subprocess_sha256")), "One-hot correction changed a source, target, seed assignment or row setting")
    evidence = check_inputs(parent, current, data, spec, indices, vectors, prior)
    return {**evidence, "previous_preparation_id": parent.prepared_id, "preparation_id": current.prepared_id,
            "partition_id": pid, "split_seed": split["split_seed"], "split_manifest_id": split["manifest_id"],
            "split_file_sha256": prior["split_file_sha256"]}


def build_report(archive):
    from scripts.legacy_onehot import ADAPTER_SOURCES, apply_onehot

    for path, digest in ((PREVIOUS, PREVIOUS_SHA256), (archive, ARCHIVE_HASH), (MANIFEST, MANIFEST_HASH),
                         (PROTOCOL, PROTOCOL_SHA256)):
        require(sha(path) == digest, f"Bound input differs: {path}")
    previous, manifest, protocol = read(PREVIOUS), read(MANIFEST), read(PROTOCOL)
    require(all(sha(ROOT / p) == h for p, h in previous["source_files_sha256"].items()), "Joint predecessor source differs")
    env = canonical_hash(environment_identity())
    require(env == manifest["environment_id"] and
            capture_provenance()["code_and_config_sha256"] == manifest["provenance"]["code_and_config_sha256"],
            "Different reference environment or scientific sources")
    tasks = registered_pairs(manifest["nodes"], previous)
    contexts = {(node["context"]["dataset"], node["spec"]["split_seed"], node["context"]["split_path"],
                 node["context"]["split_file_sha256"], node["context"]["split_manifest_id"], node["context"]["dataset_fingerprint"])
                for node in manifest["nodes"] if node["kind"] == "fit" and 2000 <= node["spec"]["split_seed"] <= 2004}
    require(len(contexts) == len(DATASETS)*len(SEEDS), "Inconsistent controlled split bindings")
    del manifest
    datasets = {}
    for ds in DATASETS:
        data, spec = load_dataset(ds), load_spec(ds)
        vectors, fp = split_check.source_vectors(data, spec), dataset_fingerprint(data)
        cells = {}
        for seed in SEEDS:
            prior = previous["datasets"][ds][str(seed)]
            key = (ds, 2000 + seed - 42, prior["split_path"], prior["split_file_sha256"], prior["split_manifest_id"], fp)
            path = ROOT / prior["split_path"]
            require(key in contexts and prior["dataset_fingerprint"] == fp and sha(path) == prior["split_file_sha256"],
                    "Split or fingerprint differs from the joint report and campaign")
            split = read(path)
            parent = joint.apply_joint_split(german.prepare_german_group(archive, ds, seed), data, spec, split)
            current = apply_onehot(parent, data, spec, split)
            cell = check_cell(parent, current, prior, split, data, spec, vectors, protocol)
            cell["families"] = {}
            for family in LEGACY_FAMILIES:
                roles = check_roles(ds, family, seed, current.metadata["rng_seeds"], prior["families"][family]["seed_roles"], protocol)
                cell["families"][family] = {"task_ids": tasks[ds, seed, family], "seed_roles": roles}
            cells[str(seed)] = cell
        datasets[ds] = cells
    files = {*ADAPTER_SOURCES, "scripts/legacy_training_audit.py", "scripts/legacy_pilot_audit.py",
             "scripts/check_favorable_labels.py", "scripts/check_joint_split.py", "scripts/check_onehot.py"}
    report = {"kind": "track_l_onehot_preparation", "schema_version": 1, "datasets": datasets,
              "dataset_split_pairs": sum(map(len, datasets.values())), "registered_family_pairs": len(tasks),
              "partitions_checked": sum(len(cell["partitions"]) for cells in datasets.values() for cell in cells.values()),
              "held_out_unknown_category_cells": sum(cell["partitions"][p]["unknown_category_cells"] for cells in datasets.values()
                                                    for cell in cells.values() for p in ("validation", "test")),
              "predictor_fit_calls": 0, "source_files_sha256": {p: sha(ROOT / p) for p in sorted(files)},
              "manifest_sha256": MANIFEST_HASH, "preceding_evidence_sha256": PREVIOUS_SHA256, "environment_id": env,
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
        require(read(args.verify) == report, "Saved one-hot evidence differs from replay")
    print(json.dumps({k: report[k] for k in ("report_id", "dataset_split_pairs", "registered_family_pairs", "partitions_checked",
                                             "held_out_unknown_category_cells", "predictor_fit_calls")}))


if __name__ == "__main__":
    main()
