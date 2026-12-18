"""Bind the 600 planned Track L and D18 tasks on laptop A without executing any of them."""
import argparse
import json
import os
from pathlib import Path
import re

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(6)
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

from research.artifacts import canonical_hash
from research.campaign import _write_immutable
from research.data import load_dataset
from research.registry import DATASETS, LADDER, LEGACY_FAMILIES
from scripts import legacy_accounting, legacy_rung_protocol
from scripts.legacy_accounting import require
from scripts.legacy_balancing import make_d18_plan
from scripts.legacy_favorable_labels import RUNG_PROTOCOL, RUNG_PROTOCOL_SHA256
from scripts.legacy_onehot import ADAPTER_SOURCES
from scripts.legacy_partition_accounting import SEEDS, _row_digest
from scripts.legacy_rung_protocol import ACCOUNTING_SHA256, resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


ARCHIVE = ROOT.parent / "FairLearn-archives" / legacy_accounting.ARCHIVE_NAME
# The final adapter includes its predecessor adapters. Include the separate
# D18 sampler and independent output audits that are outside that import chain.
SOURCES = (*ADAPTER_SOURCES, "scripts/legacy_balancing.py", "scripts/legacy_pilot_audit.py",
           "scripts/legacy_favorable_audit.py", "scripts/legacy_training_audit.py",
           "scripts/verify_analysis_snapshot.py", "scripts/legacy_bind.py")
ROLES = ("split_seed", "training_seed", "adb_training_seed", "prediction_seed")


def bind_tasks(accounting, protocol, context_id):
    """Resolve each distinct registry node once. Binding IDs describe requests, never fitted outputs."""
    require(re.fullmatch(r"[0-9a-f]{64}", context_id), "Expected a SHA-256 context identity")
    tasks = accounting["workload"]["tasks"]
    require(len(tasks) == len({t["node_id"] for t in tasks}) == 600, "Missing or duplicate Track L/D18 task")
    adult = {p["legacy_seed"]: p["d18"] for p in accounting["historical_partitions"]["adult"]}
    expected = {(d, s, f, r) for d in DATASETS for s in SEEDS for f in LEGACY_FAMILIES
                for r in (*LADDER, "d18") if d == "adult" or r != "d18"}
    bound = {}
    eligible = 0
    # The archived list is sorted by hash. Visit historical comparators before D18.
    for task in sorted(tasks, key=lambda t: (t["kind"] == "legacy_fit", t["node_id"])):
        dataset, seed, family = task["dataset"], task["legacy_seed"], task["family"]
        d18 = task["kind"] == "legacy_fit"
        rungs = task["rungs"]
        require(task["kind"] in legacy_accounting.OPERATIONS and
                task["operations"] == legacy_accounting.OPERATIONS[task["kind"]] and
                (rungs == [] if d18 else bool(rungs)), "Unexpected branch or task operations")
        for label in (["d18"] if d18 else rungs):
            key = dataset, seed, family, label
            require(key in expected, "Duplicate or unexpected ladder membership")
            expected.remove(key)
        rung = "historical" if d18 else rungs[0]
        roles = resolve_rung(dataset, family, seed, rung)
        cell = protocol["bindings"][f"{dataset}/{seed}"]
        partition = cell[rung]
        require(all(cell[r] == partition and resolve_rung(dataset, family, seed, r) == roles
                    for r in rungs), "Aliased rungs differ in partition or seed roles")
        require(partition["split_seed"] == roles["split_seed"] and
                (partition["split_manifest_id"] is not None) == (roles["partition_mode"] == "controlled_manifest"),
                "Partition differs from the resolved split")
        record = protocol["partitions"][partition["partition_id"]]
        require(record["partition_id"] == partition["partition_id"], "Different partition identity")
        row = {k: task[k] for k in ("node_id", "kind", "dataset", "family", "legacy_seed", "rungs",
                                     "comparator_task_id")}
        row.update(context_id=context_id, rung="d18" if d18 else roles["rung"],
                   partition_id=partition["partition_id"], split_manifest_id=partition["split_manifest_id"],
                   comparator_binding_id=None)
        if d18:
            parent = bound.get(task["comparator_task_id"])
            require(parent and parent["rung"] == "historical" and
                    all(parent[k] == row[k] for k in ("dataset", "family", "legacy_seed", "partition_id")),
                    "D18 requires the matched historical comparator")
            plan = adult[seed]
            require(task["effective_model_seed"] == roles["training_seed"] and plan["sampler_seed"] == 6000
                    and task["oversampling_plan_key"] == f"adult/{seed}/6000", "D18 model seed or sampler differs")
            row.update(comparator_binding_id=parent["binding_id"], sampling_plan_sha256=canonical_hash(plan),
                       seed_roles={"split_seed": seed, "training_seed": roles["training_seed"], "sampler_seed": 6000})
        else:
            require(task["comparator_task_id"] is None, "Unexpected comparator on a main task")
            support = min(record["validation_group_counts"].values())
            eligible += int(support >= 50)
            row.update(seed_roles={k: roles[k] for k in ROLES}, minimum_validation_group=support,
                       guard_support_eligible=support >= 50)
        bound[row["node_id"]] = {**row, "binding_id": canonical_hash(row)}
    require(not expected, "Missing ladder memberships")
    main = sum(r["kind"] == "legacy_task" for r in bound.values())
    require(main == 580 and protocol["ceo_counts"] == {
        "guard_support_eligible_tasks": eligible, "guard_support_skip_tasks": main - eligible,
        "raw_candidate_requests": 3 * main, "guard_candidate_requests_if_reached": 3 * eligible,
        "raw_only_requests_below_support": 3 * (main - eligible)}, "CEO support accounting differs")
    return list(bound.values())


def verify_d18_draws(adult, labels):
    """Check the actual sampler's indices against the independent archive reconstruction."""
    require(sorted(row["legacy_seed"] for row in adult) == list(SEEDS), "Missing or duplicate D18 split")
    for cell in adult:
        # Only Adult has the same positive class in the historical and controlled tracks.
        train = legacy_rung_protocol.historical_indices(labels, cell)["train"]
        plan = make_d18_plan(train, labels[train])
        expected = cell["d18"]
        require(all(plan.metadata[k] == v for k, v in expected.items())
                and _row_digest(train[plan.indices]) == expected["shuffled_training_rows_sha256"],
                "D18 sampler, multiplicities or final training order differ from archived accounting")


def build_report(archive_path=ARCHIVE):
    require(os.environ.get("LOKY_MAX_CPU_COUNT") == "6", "Use the reference legacy pilot thread settings")
    sources = {name: sha(ROOT / name) for name in SOURCES}
    freeze_sha = sha(FROZEN)
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    ref = ledger["evidence"]["legacy_accounting"]
    path = FROZEN.parent / ref["path"]
    require(sha(path) == ref["sha256"] == ACCOUNTING_SHA256 and
            sha(RUNG_PROTOCOL) == RUNG_PROTOCOL_SHA256, "Historical evidence checksum differs")
    # This replays verify_manifest (including machine and environment), the
    # archived ZIP inventory, historical rows, registry aliases and D18 draws.
    accounting = legacy_accounting.build_report(archive_path)
    require(accounting == read(path) and all(accounting[k] == registration[k] for k in
            ("manifest_id", "manifest_sha256", "registry_sha256", "environment_id")),
            "Reconstructed workload differs from frozen accounting")
    rungs = legacy_rung_protocol.build_report()
    require(rungs == read(RUNG_PROTOCOL), "Reconstructed partition or RNG evidence differs")
    verify_d18_draws(accounting["historical_partitions"]["adult"], load_dataset("adult").labels)
    manifest = read(legacy_accounting.MANIFEST)
    context = {"manifest_id": accounting["manifest_id"], "manifest_sha256": accounting["manifest_sha256"],
               "provenance_id": manifest["provenance_id"], "machine_id": manifest["provenance"]["environment"]["machine_id"],
               "environment_id": accounting["environment_id"], "archive_sha256": legacy_accounting.ARCHIVE_HASH,
               "LOKY_MAX_CPU_COUNT": os.environ["LOKY_MAX_CPU_COUNT"],
               "freeze_sha256": freeze_sha, "accounting_sha256": ref["sha256"],
               "rung_protocol_sha256": RUNG_PROTOCOL_SHA256, "source_files_sha256": sources}
    context_id = canonical_hash(context)
    tasks = bind_tasks(accounting, rungs, context_id)
    require(sha(FROZEN) == freeze_sha and sha(legacy_accounting.MANIFEST) == accounting["manifest_sha256"] and
            all(sha(ROOT / name) == digest for name, digest in sources.items()), "Binding inputs changed")
    report = {"schema_version": 1, "kind": "track_l_task_bindings", "context": context, "context_id": context_id,
              "tasks": tasks, "totals": accounting["workload"]["totals"], "ceo_counts": rungs["ceo_counts"],
              "d18_draws_verified": len(SEEDS), "fit_calls": 0, "legacy_tasks_executed": 0,
              "scope": "Planning evidence only. The controlled manifest remains unchanged. CEO counts assume usable parents."}
    return {**report, "report_id": canonical_hash(report)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path, help="Write immutable task bindings")
    action.add_argument("--verify", type=Path, help="Rebuild and compare every saved field")
    args = parser.parse_args(argv)
    report = build_report(args.archive)
    if args.output:
        _write_immutable(args.output, report)
    if args.verify:
        require(canonical_hash(read(args.verify)) == canonical_hash(report), "Saved Track L task bindings differ")
    print(json.dumps({k: report[k] for k in ("report_id", "totals", "ceo_counts", "fit_calls")}, indent=2))


if __name__ == "__main__":
    main()
