"""Resolve Track L RNG roles, ordered partitions and raw CEO identities without training."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from sklearn.model_selection import train_test_split

from research.artifacts import canonical_hash
from research.data import PROJECT_ROOT, load_dataset, load_spec, sha256_file
from research.registry import DATASETS, LADDER, LEGACY_FAMILIES
from research.splits import PARTITIONS, split_indices
from scripts.legacy_partition_accounting import SEEDS, _historical_vectors, _row_digest


ACCOUNTING = "docs/phase2/legacy_accounting_2026-11-21.json"
ACCOUNTING_SHA256 = "62e4776796906bcd862d380f84edd90898302f80eb5212e2fd335f94a6ab6862"
CONSTRAINTS = ("fnr", "fpr", "weighted")


def resolve_rung(dataset, family, legacy_seed, rung):
    """Use original split membership until the split rung, including at the German age change."""
    if dataset not in DATASETS or family not in LEGACY_FAMILIES or rung not in LADDER:
        raise ValueError("Unknown Track L dataset, family or rung")
    if type(legacy_seed) is not int or legacy_seed not in SEEDS:
        raise ValueError("Track L requires an integer legacy seed from 42 through 46")
    if rung == "german_group" and dataset != "german":
        rung = "separated_rng"
    level = LADDER.index(rung)
    offset = legacy_seed - SEEDS[0]
    separated = level >= LADDER.index("separated_rng")
    joint = level >= LADDER.index("joint_60_20_20_split")
    model_seed = 1000 + offset if separated else legacy_seed
    return {
        "dataset": dataset, "family": family, "legacy_seed": legacy_seed, "rung": rung,
        "partition_mode": "controlled_manifest" if joint else "legacy_original_ordinals",
        "split_seed": 2000 + offset if joint else legacy_seed,
        "training_seed": 42 if family == "TabNet" and not separated else model_seed,
        "adb_training_seed": model_seed, "prediction_seed": 3000 if separated else legacy_seed,
        "favorable_labels": level >= LADDER.index("favorable_labels"),
        "controlled_german_group": dataset == "german" and level >= LADDER.index("german_group"),
    }


def ceo_candidate_identity(*, parent_id, partition_id, implementation_id, cost_constraint, prediction_seed):
    """Identify one raw candidate for both guard and unguarded consumers.

    parent_id must bind the actual ADB parent and predictions. partition_id
    must bind ordered rows, outcome coding and groups. implementation_id must
    identify the adapter and library environment. A guard choice or threshold
    never enters the identity of its raw input.
    """
    for value in (parent_id, partition_id, implementation_id):
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("Raw CEO requires SHA-256 identities for its parent, partition and implementation")
    if cost_constraint not in CONSTRAINTS:
        raise ValueError("Unknown Track L raw CEO cost constraint")
    if type(prediction_seed) is not int or prediction_seed not in (*SEEDS, 3000):
        raise ValueError("Unexpected Track L CEO prediction seed")
    identity = {
        "kind": "track_l_raw_ceo", "schema_version": 1,
        "parent_id": parent_id, "partition_id": partition_id, "implementation_id": implementation_id,
        "cost_constraint": cost_constraint, "prediction_seed": prediction_seed,
        "fit_partition": "validation", "parent_score_transform": "legacy_clip_0.001_0.999",
        "input_label_rule": "clipped_score >= 0.5", "decision_threshold": 0.5,
        "ceo_validity": "legacy_library_comparison", "raw_mix_rates_retained": True,
    }
    return {**identity, "candidate_id": canonical_hash(identity)}


def historical_indices(labels, audited):
    """Reconstruct from the historical target and require the recorded order on all three splits."""
    seed = audited["legacy_seed"]
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Unknown historical partition seed")
    rows = np.arange(len(labels), dtype=np.int64)
    train_val, test = train_test_split(rows, test_size=.3, random_state=seed, stratify=labels)
    train, val = train_test_split(train_val, test_size=.1 / (1 - .3), random_state=seed,
                                  stratify=labels[train_val])
    indices = {"train": train, "validation": val, "test": test}
    if {k: _row_digest(v) for k, v in indices.items()} != audited["partition_ordinals_sha256"]:
        raise ValueError("Historical partition order differs from the archived reconstruction")
    return indices


def partition_record(raw_hash, indices, labels, groups):
    """Bind both ordered row membership and the label/group vectors actually used on those rows."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if (labels.ndim != 1 or groups.shape != labels.shape or not np.isin(labels, (0, 1)).all()
            or not np.isin(groups, (0, 1)).all()):
        raise ValueError("Labels and groups must be aligned binary vectors")
    if set(indices) != set(PARTITIONS):
        raise ValueError("Expected exactly train, validation and test")
    indices = {p: np.asarray(indices[p]) for p in PARTITIONS}
    if any(v.ndim != 1 or not len(v) or v.dtype.kind not in "iu" for v in indices.values()):
        raise ValueError("Partition rows must be nonempty vectors of integer ordinals")
    if not np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(len(labels))):
        raise ValueError("Partition rows must cover each original CSV row exactly once")
    rows = {p: _row_digest(indices[p]) for p in PARTITIONS}
    vectors = {p: {"y_sha256": _row_digest(labels[indices[p]]), "a_sha256": _row_digest(groups[indices[p]])}
               for p in PARTITIONS}
    context = {"schema_version": 1, "raw_sha256": raw_hash, "partition_ordinals_sha256": rows,
               "ordered_labels_and_groups": vectors}
    support = np.bincount(groups[indices["validation"]].astype(int), minlength=2)
    return {**context, "partition_id": canonical_hash(context),
            "validation_group_counts": {str(group): int(count) for group, count in enumerate(support)}}


def _verified_json(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"Pinned evidence differs: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_report(root=PROJECT_ROOT):
    """Check every L partition against the accounting ZIP reconstruction or bound controlled split."""
    root = Path(root)
    accounting = _verified_json(root / ACCOUNTING, ACCOUNTING_SHA256)
    manifest_id = accounting["manifest_id"]
    manifest = _verified_json(root / "data/prepared/campaign" / f"manifest-{manifest_id[:16]}.json",
                              accounting["manifest_sha256"])
    contexts = {(n["context"]["dataset"], n["spec"]["split_seed"]): n["context"]
                for n in manifest["nodes"] if n["kind"] == "fit"}
    del manifest
    records, bindings = {}, {}
    for dataset in DATASETS:
        data = load_dataset(dataset, root=root)
        spec = load_spec(dataset, root=root)
        raw_hash = spec["raw_sha256"]
        historical_y, historical_a = _historical_vectors((root / "data/raw" / spec["raw_file"]).read_bytes(), dataset)
        expected_ids = [f"{dataset}:{raw_hash[:12]}:{i:06d}" for i in range(len(historical_y))]
        if not np.array_equal(data.sample_ids, expected_ids):
            raise ValueError("Track L needs a verified one-to-one mapping of prepared IDs to original CSV rows")
        if dataset != "german" and not np.array_equal(data.groups, historical_a):
            raise ValueError("Unexpected group-definition change on a non-German dataset")
        for audited in accounting["historical_partitions"][dataset]:
            seed = audited["legacy_seed"]
            old_indices = historical_indices(historical_y, audited)
            joint_seed = 2000 + (seed - SEEDS[0])
            context = contexts[dataset, joint_seed]
            split = _verified_json(root / context["split_path"], context["split_file_sha256"])
            if split["manifest_id"] != context["split_manifest_id"] or split["split_seed"] != joint_seed:
                raise ValueError("Controlled split differs from bound campaign identity")
            new_indices = split_indices(split, data)
            cell = {}
            for rung in LADDER:
                recipe = resolve_rung(dataset, "RF", seed, rung)
                joint = recipe["partition_mode"] == "controlled_manifest"
                labels = data.labels if recipe["favorable_labels"] else historical_y
                groups = data.groups if recipe["controlled_german_group"] else historical_a
                rec = partition_record(raw_hash, new_indices if joint else old_indices, labels, groups)
                if rung == "historical" and rec["validation_group_counts"] != audited["validation_group_counts"]:
                    raise ValueError("Historical validation support differs from the audited reconstruction")
                pid = rec["partition_id"]
                records[pid] = rec
                cell[rung] = {"partition_id": pid, "split_seed": recipe["split_seed"],
                              "split_manifest_id": split["manifest_id"] if joint else None}
            bindings[f"{dataset}/{seed}"] = cell

    counts = Counter()
    for task in accounting["workload"]["tasks"]:
        if task["kind"] != "legacy_task":
            continue
        cell = bindings[f"{task['dataset']}/{task['legacy_seed']}"]
        ids = {cell[rung]["partition_id"] for rung in task["rungs"]}
        if len(ids) != 1:
            raise ValueError("A registry alias resolves to different partition inputs")
        support = min(records[ids.pop()]["validation_group_counts"].values())
        counts["raw_candidate_requests"] += len(CONSTRAINTS)
        if support >= 50:
            counts["guard_support_eligible_tasks"] += 1
            counts["guard_candidate_requests_if_reached"] += len(CONSTRAINTS)
        else:
            counts["guard_support_skip_tasks"] += 1
            counts["raw_only_requests_below_support"] += len(CONSTRAINTS)
    seed_roles = {}
    for seed in SEEDS:
        seed_roles[str(seed)] = {}
        for rung in ("historical", "separated_rng", "joint_60_20_20_split"):
            tree = resolve_rung("adult", "RF", seed, rung)
            tabnet = resolve_rung("adult", "TabNet", seed, rung)
            seed_roles[str(seed)][rung] = {"tree_training": tree["training_seed"],
                "adb_training": tree["adb_training_seed"], "tabnet_training": tabnet["training_seed"],
                "split": tree["split_seed"], "ceo_prediction": tree["prediction_seed"]}
    report = {"schema_version": 1, "kind": "track_l_rung_protocol", "accounting_sha256": ACCOUNTING_SHA256,
              "manifest_sha256": accounting["manifest_sha256"], "source_sha256": sha256_file(Path(__file__)),
              "bindings": bindings, "partitions": records, "seed_roles_from_rung": seed_roles,
              "ceo_counts": dict(counts), "raw_constraints_in_guard_tie_order": list(CONSTRAINTS),
              "scope": "Matched ladder assignments; counts assume the parent reaches calibration. Failures retained.",
              "fit_calls": 0, "protocol_frozen": False}
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--output", type=Path, help="write a new immutable partition audit")
    actions.add_argument("--verify", type=Path, help="compare every saved field to a fresh reconstruction")
    args = parser.parse_args()
    report = build_report()
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    if args.verify and json.loads(args.verify.read_text(encoding="utf-8")) != report:
        raise ValueError("Saved rung protocol audit differs from reconstruction")
    print(json.dumps({"report_id": report["report_id"], **report["ceo_counts"], "fit_calls": 0}, indent=2))


if __name__ == "__main__":
    main()
