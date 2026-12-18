"""Reconstruct the nominal L and D18 workloads without running the historical backend."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from research.artifacts import canonical_hash
from research.campaign import verify_manifest, _write_immutable
from research.registry import DATASETS, LADDER, LEGACY_FAMILIES, _Builder
from scripts.run_measured_pilot import ROOT, read, sha


ARCHIVE_NAME = "fairlens-pre-research-2026-11-16.zip"
ARCHIVE_HASH = "9e50ffc5674db7b8a3a891026e80fb72f089809fa51a8e5e6e1ea36e568a6b72"
TAG_COMMIT = "3d36838fe9c99b507c936658b66c9e04b1bc5c82"
MANIFEST = ROOT / "data/prepared/campaign/manifest-0b2a403dd197c243.json"
MANIFEST_HASH = "c26db2024a4925ed2780a890931f6f5b1c61987a094d00657744d8ad956be293"
SOURCE_LOCATIONS = {
    "backend/main.py": {"seed_loop": [440, 466], "first_seed_extras": [472, 481], "family_loop": [483, 498]},
    "backend/fairness_engine.py": {"historical_split": [235, 246], "family_model_fit": [423, 466],
        "tabnet_fit": [477, 499], "adb_fallback": [540, 580], "feature_importance": [594, 604],
        "smote": [670, 741], "baseline_and_reweighing": [754, 799], "adb": [802, 818],
        "ceo_support_and_candidates": [846, 887], "guard_returns_existing_result": [884, 892]},
    "backend/_run_adb_subprocess.py": {"single_adversary_fit": [64, 86]},
}
OPERATIONS = {
    "legacy_task": {"baseline": 1, "reweighted": 1, "adb": 1, "d18_baseline": 0,
                    "reweighing_transforms": 1, "ceo_candidate_slots": 3, "guard_refits": 0},
    "legacy_fit": {"baseline": 0, "reweighted": 0, "adb": 0, "d18_baseline": 1,
                   "reweighing_transforms": 0, "ceo_candidate_slots": 0, "guard_refits": 0},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def account_legacy_nodes(nodes):
    """Check complete blocked-node identity, including registry membership and D18 edges."""
    expected = _Builder({})
    expected.legacy()
    seen = set()
    tasks = []
    by_dataset = {d: Counter(main_tasks=0, d18_tasks=0) for d in DATASETS}
    by_rung = {name: {"labels": 0, "new_main_tasks": 0} for name in LADDER}
    totals = Counter(main_tasks=0, rung_memberships=0, aliased_memberships=0, d18_tasks=0)
    for node in nodes:
        kind = node["kind"]
        if kind not in OPERATIONS:
            require(not {"L", "L_D18"}.intersection(node["experiments"]), "Unexpected legacy node kind")
            continue
        key = node["node_id"]
        require(key in expected.nodes and key not in seen, "Unreviewed or duplicate legacy identity")
        planned = expected.nodes[key]
        require(all(node[k] == planned[k] for k in ("kind", "spec", "experiments", "dependencies"))
                and sorted(node["memberships"]) == sorted(planned["memberships"])
                and sorted(node["blocked_by"]) == sorted(planned["execution_blocked_by"])
                and node["context"] is None and node["scientific_id"] is None,
                "Legacy identity, rung, execution state or comparator differs from registry")
        seen.add(key)
        spec = node["spec"]
        rungs = sorted((m.rsplit(":", 1)[1] for m in node["memberships"]), key=LADDER.index)
        operations = OPERATIONS[kind]
        task = {"node_id": key, "kind": kind, "dataset": spec["dataset"], "family": spec["family"],
                "legacy_seed": spec["legacy_seed"], "rungs": rungs,
                "comparator_task_id": spec.get("comparator_task_id"), "operations": dict(operations)}
        count_key = "main_tasks" if kind == "legacy_task" else "d18_tasks"
        totals[count_key] += 1
        totals.update(operations)
        by_dataset[spec["dataset"]][count_key] += 1
        by_dataset[spec["dataset"]].update(operations)
        if rungs:
            totals["rung_memberships"] += len(rungs)
            totals["aliased_memberships"] += len(rungs) - 1
            by_rung[rungs[0]]["new_main_tasks"] += 1
            for rung in rungs:
                by_rung[rung]["labels"] += 1
        tasks.append(task)
    require(seen == set(expected.nodes), "Missing legacy tasks or D18 comparators")
    for counts in (totals, *by_dataset.values()):
        counts["predictor_requests"] = sum(counts[k] for k in ("baseline", "reweighted", "adb", "d18_baseline"))
    return {"totals": dict(totals), "by_dataset": {d: dict(c) for d, c in by_dataset.items()},
            "by_rung": by_rung, "tasks": sorted(tasks, key=lambda row: row["node_id"])}


def inspect_archive(archive_path):
    from scripts.legacy_partition_accounting import historical_partitions

    require(sha(archive_path) == ARCHIVE_HASH, "Archive differs from the recorded preservation digest")
    with ZipFile(archive_path) as archive:
        inventory = json.loads(archive.read("MANIFEST.json"))["files"]
        members = set(archive.namelist())
        require(len(members) == len(archive.namelist()) == len(inventory) + 1
                and members == {"MANIFEST.json", *(f["path"] for f in inventory)},
                "Unexpected archive membership")
        for item in inventory:
            content = archive.read(item["path"])
            require(len(content) == item["bytes"] and hashlib.sha256(content).hexdigest() == item["sha256"],
                    "Archived entry checksum differs")
        require(archive.read("metadata/fyp-tag-commit.txt").decode().strip() == TAG_COMMIT, "Historical tag differs")
        tag_bytes = archive.read("metadata/fyp-tag.zip")
        sources = {}
        with ZipFile(io.BytesIO(tag_bytes)) as tag:
            require(tag.comment.decode() == TAG_COMMIT, "Unexpected archived Git commit")
            for path, spans in SOURCE_LOCATIONS.items():
                tagged = tag.read(path)
                working = archive.read("working-copy/" + path)
                require(tagged.splitlines() == working.splitlines(), "Archived executable sources differ")
                sources[path] = {"tagged_sha256": hashlib.sha256(tagged).hexdigest(),
                                 "archived_working_copy_sha256": hashlib.sha256(working).hexdigest(),
                                 "line_ranges_in_tag": spans}
        sessions = []
        for name in sorted(members):
            if name.startswith("working-copy/backend/cache/") and name.endswith("/results.json"):
                config = json.loads(archive.read(name))["config"]
                require(set(config["models"]) == set(LEGACY_FAMILIES) and len(config["models"]) == 4
                        and set(config["mitigation_steps"]) == {"Reweighing", "ADB", "CEO"}
                        and config["n_seeds"] == 5 and config["test_size"] == .3,
                        "Historical configuration differs from the reviewed L pipeline")
                sessions.append({"member": name, "session": config["session_name"], "models": config["models"],
                                 "smote_variants": config["smote_variants"]})
        require(len(sessions) == 4, "Expected the four archived dashboard sessions")
        partitions = historical_partitions(archive)
    return ({"archive_filename": ARCHIVE_NAME, "archive_sha256": ARCHIVE_HASH,
             "entries_verified": len(members), "source_tag": "v1.0-fyp", "source_commit": TAG_COMMIT,
             "tag_zip_sha256": hashlib.sha256(tag_bytes).hexdigest(), "executable_sources": sources,
             "dashboard_configurations": sessions}, partitions)


def attach_branch_counts(work, partitions):
    by_cell = {(dataset, p["legacy_seed"]): p for dataset, rows in partitions.items() for p in rows}
    require(set(by_cell) == {(dataset, seed) for dataset in DATASETS for seed in range(42, 47)}
            and sum(map(len, partitions.values())) == len(by_cell), "Incomplete historical partition inventory")
    supported = skipped = unknown = 0
    for task in work["tasks"]:
        cell = by_cell[task["dataset"], task["legacy_seed"]]
        if task["kind"] == "legacy_fit":
            task["oversampling_plan_key"] = f"adult/{task['legacy_seed']}/6000"
            task["effective_model_seed"] = 42 if task["family"] == "TabNet" else task["legacy_seed"]
            continue
        if task["rungs"] == ["historical"]:
            minimum = cell["minimum_validation_group"]
            passed = minimum >= 50
            supported += int(passed)
            skipped += int(not passed)
            task["tag_guard_candidate_requests_if_reached"] = 3 if passed else 0
            task["historical_validation_min_group"] = minimum
        else:
            unknown += 1
            task["tag_guard_candidate_requests_if_reached"] = None
    n = work["totals"]["main_tasks"]
    return {"scope": "Candidate requests conditional on reaching CEO with usable inputs. Fits and selections were not observed.",
            "historical_support_pass": supported, "historical_support_skip": skipped,
            "corrected_tasks_without_verified_partition": unknown,
            "guarded_candidate_requests_lower": 3 * supported,
            "guarded_candidate_requests_upper": 3 * (supported + unknown),
            "tag_rule": "Below 50 validation rows in either group, copy the family-specific RW metrics. Otherwise try fnr, fpr and weighted once each. An unusable candidate can fail; the guard never trains a fallback.",
            "raw_candidate_accounting_scenario": {
                "policy": "Budget all three named historical candidates once per main task to preserve unguarded outputs. An identical fitted candidate supplies both raw and guarded views. This is a scheduling assumption for the pending adapter.",
                "candidate_requests": 3 * n, "extra_over_guarded_lower": 3 * skipped,
                "extra_over_guarded_upper": 3 * (skipped + unknown),
                "constraint": "A different parent, transform, seed or validity rule needs a distinct identity. The raw-output reconstruction contract still needs to be specified before running L."}}


def build_report(archive_path):
    require(sha(MANIFEST) == MANIFEST_HASH, "Bound manifest checksum differs")
    manifest = read(MANIFEST)
    verify_manifest(manifest)
    work = account_legacy_nodes(manifest["nodes"])
    archive, partitions = inspect_archive(archive_path)
    ceo = attach_branch_counts(work, partitions)
    # Only the historical rung needs a second pass if a separate tagged reference
    # implementation is run alongside the planned compatibility implementation.
    historical_cells = work["by_rung"]["historical"]["new_main_tasks"]
    configs = archive["dashboard_configurations"]
    smote = sum(len(c["models"]) * len(c["smote_variants"]) for c in configs)
    files = ("scripts/legacy_accounting.py", "scripts/legacy_partition_accounting.py",
             "tests/test_legacy_accounting.py", "tests/test_legacy_partitions.py")
    controlled = Counter(n["kind"] for n in manifest["nodes"] if n["kind"] in ("fit", "postprocess_fit"))
    report = {"schema_version": 1, "kind": "legacy_accounting", "status": "passed",
              "manifest_sha256": MANIFEST_HASH, "manifest_id": manifest["manifest_id"],
              "registry_sha256": manifest["registry_sha256"], "environment_id": manifest["environment_id"],
              "code_and_config_sha256": manifest["provenance"]["code_and_config_sha256"],
              "accounting_files_sha256": {p: sha(ROOT / p) for p in files}, "archive_evidence": archive,
              "workload": work, "historical_partitions": partitions, "ceo_accounting": ceo,
              "separate_tagged_comparison_if_run": {
                  "main_cells": historical_cells, "predictor_requests": historical_cells * 3,
                  "reweighing_transforms": historical_cells,
                  "increment_included_in_ladder_totals": False,
                  "guarded_ceo_candidate_requests_if_reached": ceo["historical_support_pass"] * 3,
                  "scope": "Additional cost of running the unmodified tag across the historical cells to compare against the compatibility implementation. The compatibility cells are already in the ladder.",
                  "dashboard_extras_if_replaying_full_cached_jobs": {"feature_importance_rf_requests": len(configs),
                      "smote_model_variant_slots": smote,
                      "primary_resampling_calls": sum(len(c["smote_variants"]) for c in configs),
                      "smote_fallback_rule": "Each failed primary resampler can try standard SMOTE once. These dashboard operations are outside the registered L and D18 outputs."}},
              "campaign_inventory": {"controlled_parent_fit_requests": controlled["fit"],
                  "controlled_postprocessor_fit_requests": controlled["postprocess_fit"],
                  "controlled_plus_legacy_nominal_predictors": controlled["fit"] + work["totals"]["predictor_requests"]},
              "counting_notes": [
                  "One nominal request may fail or return a majority prediction. In the tagged backend a failed ADB subprocess can fall back to a second, in-process attempt. Actual physical fit counts are unknown.",
                  "Preprocessing, weight estimation, sampling, predictions and policy selection are distinct from model fits. No cross-family ADB savings or cross-rung reuse are assumed beyond registry aliases.",
                  "Historical splits and D18 sampling counts are reconstructed in the pinned reference environment. The original environment, corrected RNG-to-partition mapping and raw CEO adapter remain unresolved.",
                  "There are no verified legacy elapsed times, storage estimates or full campaign cost forecasts in this evidence."],
              "fit_calls": 0, "legacy_tasks_executed": 0, "protocol_frozen": False}
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--output", type=Path, help="write a new immutable evidence file")
    actions.add_argument("--verify", type=Path, help="rebuild the accounting and compare all saved fields")
    args = parser.parse_args()
    result = build_report(args.archive)
    if args.verify:
        require(read(args.verify) == result, "Saved legacy accounting differs from reconstruction")
    else:
        _write_immutable(args.output, result)
    print(json.dumps({"report_id": result["report_id"], "totals": result["workload"]["totals"],
                      "fit_calls": result["fit_calls"]}, indent=2))


if __name__ == "__main__":
    main()
