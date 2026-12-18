"""Measure one matched Adult RF historical/D18 pair in the reference interpreter.

Inspection and verification never fit a model. The execution path is a bounded
Phase 2 timing diagnostic, separate from the campaign's blocked Track L nodes.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

from research.run import configure_cpu
configure_cpu(6)
# The tagged forest requests n_jobs=-1. Keep that recipe and limit the CPUs
# visible to joblib, just as the reference protocol bounds the native pools.
os.environ["LOKY_MAX_CPU_COUNT"] = "6"

from research.artifacts import ArtifactStore, canonical_hash
from scripts.legacy_accounting import ARCHIVE_HASH, ARCHIVE_NAME, MANIFEST, MANIFEST_HASH
from scripts.legacy_partition_accounting import SOURCES, _historical_vectors, _row_digest
from scripts.resource_monitor import ResourceMonitor, logical_storage
from scripts.run_measured_pilot import ROOT, read, sha, write_new


ARCHIVE = ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME
OUTPUT = ROOT / "artifacts/phase2-legacy-adult-rf42"
GATES = ROOT / "docs/phase2/campaign-gates-after-legacy-accounting.json"
GATES_HASH = "0f4b8763d9406ca2538c29db8c68e776eedd52d610043355cc1a7517c77d6fe3"
BRANCHES = ("historical", "d18")
SOURCE_FILES = ("run_legacy_pilot", "legacy_compatibility", "legacy_balancing", "legacy_pilot_audit",
                "legacy_rung_protocol", "legacy_accounting", "legacy_partition_accounting",
                "run_measured_pilot", "resource_monitor")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs(archive, *, live=False):
    require(sha(archive) == ARCHIVE_HASH and sha(MANIFEST) == MANIFEST_HASH
            and sha(GATES) == GATES_HASH, "Legacy archive, bound graph or gate ledger changed")
    ledger = read(GATES)
    ref = ledger["evidence"]["legacy_accounting"]
    accounting_path = GATES.parent / ref["path"]
    require(sha(accounting_path) == ref["sha256"], "Legacy accounting report changed")
    accounting = read(accounting_path)
    manifest = read(MANIFEST)
    if live:
        from research.campaign import gate_blockers, verify_manifest
        verify_manifest(manifest)
        blockers = gate_blockers(manifest, GATES, mode="pilot")
        require(not blockers, f"Reference pilot checks failed: {blockers}")
    tasks = [task for task in accounting["workload"]["tasks"] if
             (task["dataset"], task["family"], task["legacy_seed"]) == ("adult", "RF", 42)]
    historical, = [task for task in tasks if task["rungs"] == ["historical"]]
    d18, = [task for task in tasks if task["kind"] == "legacy_fit"]
    require(d18["comparator_task_id"] == historical["node_id"], "D18 comparator changed")
    nodes = {key: next(n for n in manifest["nodes"] if n["node_id"] == task["node_id"])
             for key, task in zip(BRANCHES, (historical, d18))}
    require(nodes["d18"]["dependencies"] == [nodes["historical"]["node_id"]] and
            all(n["blocked_by"] and n["scientific_id"] is None for n in nodes.values()),
            "Expected the planning-only legacy identities in the bound graph")
    partition, = [p for p in accounting["historical_partitions"]["adult"] if p["legacy_seed"] == 42]
    with ZipFile(archive) as bundle:
        source = _historical_vectors(bundle.read("working-copy/data/raw/" + SOURCES["adult"][0]), "adult")
    binding = {"purpose": "representative_pre_freeze_legacy_timing", "dataset": "adult", "family": "RF",
               "legacy_seed": 42, "sampler_seed": 6000, "threads": 6,
               "archive_sha256": ARCHIVE_HASH, "manifest_sha256": MANIFEST_HASH, "ledger_sha256": GATES_HASH,
               "accounting_sha256": ref["sha256"], "manifest_id": manifest["manifest_id"],
               "environment_id": manifest["environment_id"], "provenance_id": manifest["provenance_id"],
               "node_ids": {k: v["node_id"] for k, v in nodes.items()},
               "adapter_sources_sha256": {s: sha(ROOT / f"scripts/{s}.py") for s in SOURCE_FILES}}
    return binding, partition, source


def check_preparation(prepared, partition, source):
    import numpy as np
    from scripts.legacy_balancing import make_d18_plan
    require(set(prepared.parts) == {"train", "validation", "test"}, "Incomplete historical partition")
    for name, p in prepared.parts.items():
        require(_row_digest(p.rows) == partition["partition_ordinals_sha256"][name] and
                np.array_equal(source[0][p.rows], p.y) and np.array_equal(source[1][p.rows], p.a),
                f"Archived {name} row order, labels or protected groups differ")
    train = prepared.parts["train"]
    plan = make_d18_plan(train.rows, train.y)
    require(all(plan.metadata[k] == v for k, v in partition["d18"].items()),
            "D18 sampler disagrees with the independently reconstructed archive")


def fit_branch(directory, prepared, branch, binding, partition, source):
    from scripts.legacy_compatibility import run_historical
    from scripts.legacy_pilot_audit import audit_outputs
    directory.mkdir()
    start = time.perf_counter()
    with (directory / "run.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        meta, arrays = run_historical(prepared, "RF", d18=branch == "d18")
    run_seconds = time.perf_counter() - start
    # Keep each branch's raw evidence even if a subsequent audit or branch fails.
    write_new(directory / "stages.json", meta)
    ArtifactStore._arrays(directory / "predictions.npz", arrays)
    metrics, audit = audit_outputs(meta, arrays, partition, branch, source_vectors=source)
    write_new(directory / "metrics.json", metrics)
    return {"node_id": binding["node_ids"][branch], "adapter_elapsed_seconds": run_seconds,
            "majority_fallbacks": [name for name, info in meta["stages"].items() if "majority_fallback" in info],
            "payload_storage": logical_storage(directory), "audit": audit,
            "checksums": {p.name: sha(p) for p in sorted(directory.iterdir())}}


def outcome(branches):
    fits = sum(branches[b]["audit"]["predictor_fit_attempts"] for b in BRANCHES)
    complete = fits == 4 and all(
        set(branches[b]["audit"]["stage_statuses"].values()) == {"success"} and not branches[b]["majority_fallbacks"]
        for b in BRANCHES)
    return {"status": "complete" if complete else "partial", "predictor_fit_attempts": fits,
            "stage_status_counts": {b: branches[b]["audit"]["status_counts"] for b in BRANCHES}}


def run(output, archive):
    from joblib import effective_n_jobs
    from scripts.legacy_compatibility import prepare_historical
    require(not output.exists(), "This pilot attempt already exists. Use --verify for saved work.")
    wall_start = time.perf_counter()
    monitor = ResourceMonitor().start()
    started = datetime.now(timezone.utc).isoformat()
    binding, partition, source = inputs(archive, live=True)
    jobs = effective_n_jobs(-1)
    require(1 <= jobs <= 6, "The tagged RF would exceed the six-thread reference limit")
    prepared = prepare_historical(archive, "adult", 42)
    check_preparation(prepared, partition, source)
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "request.json", binding)
    branches = {}
    try:
        for branch in BRANCHES:
            print(f"Running {branch} Adult RF at seed 42", flush=True)
            branches[branch] = fit_branch(output / branch, prepared, branch, binding, partition, source)
            write_new(output / f"{branch}.json", branches[branch])
        resources = monitor.stop()
        require(resources["status"] == "passed", "Resource measurement failed")
        report = {"schema_version": 1, "kind": "representative_legacy_timing", "started_at": started,
                  "finished_at": datetime.now(timezone.utc).isoformat(), "binding": binding,
                  "effective_rf_jobs": jobs, "branches": branches, "resources": resources, "outcome": outcome(branches),
                  "measured_workload_seconds": time.perf_counter() - wall_start,
                  "timing_scope": "Adapter times include model, candidate and prediction work. Worker time also includes live gates, shared data preparation, artifact writing and masked checks.",
                  "storage_scope": "Branch payload files, including numeric predictions, stage diagnostics, metrics and log. Request, checksums and timing sidecars are additional.",
                  "memory_scope": "Current reference process. ADB subprocess memory is excluded from the worker peak.",
                  "protocol_frozen": False}
        write_new(output / "measurement.json", {**report, "report_id": canonical_hash(report)})
    except Exception as exc:
        resources = monitor.result if hasattr(monitor, "result") else monitor.stop()
        write_new(output / "interruption.json", {"completed_branches": list(branches),
                  "type": type(exc).__name__, "error": str(exc), "resources": resources})
        raise


def verify(output, archive):
    import math
    import numpy as np
    from scripts.legacy_pilot_audit import audit_outputs
    from scripts.summarize_measured_pilot import _resource_checks
    binding, partition, source = inputs(archive)
    report = read(output / "measurement.json")
    require(read(output / "request.json") == binding == report["binding"] and
            report["report_id"] == canonical_hash({k: v for k, v in report.items() if k != "report_id"}),
            "Measurement or source binding differs")
    require(set(report["branches"]) == set(BRANCHES) and report["resources"]["status"] == "passed",
            "Incomplete measured pair")
    _resource_checks(report["resources"], report["measured_workload_seconds"])
    baseline_id = None
    for branch in BRANCHES:
        directory = output / branch
        item = report["branches"][branch]
        require(item == read(output / f"{branch}.json") and item["node_id"] == binding["node_ids"][branch]
                and math.isfinite(item["adapter_elapsed_seconds"]) and item["adapter_elapsed_seconds"] > 0,
                "Invalid branch reference or timer")
        expected_files = {"predictions.npz", "metrics.json", "stages.json", "run.log"}
        require(expected_files == set(item["checksums"]) == {p.name for p in directory.iterdir()} and
                item["payload_storage"] == logical_storage(directory) and
                all(sha(directory / name) == digest for name, digest in item["checksums"].items()),
                "Branch payload bytes or checksums differ")
        stages = read(directory / "stages.json")
        fallbacks = {k for k, v in stages["stages"].items() if "majority_fallback" in v}
        require(set(item["majority_fallbacks"]) == fallbacks, "Majority fallback accounting differs")
        if branch == "historical":
            baseline_id = stages["stages"]["baseline"]["run_id"]
        else:
            require(stages["comparator_baseline_id"] == baseline_id, "D18 references a different baseline")
        with np.load(directory / "predictions.npz", allow_pickle=False) as arrays:
            metrics, audit = audit_outputs(stages, arrays, partition, branch, source_vectors=source)
        require(metrics == read(directory / "metrics.json") and audit == item["audit"],
                "Branch metrics or masked audit differ on replay")
    require(sum(b["adapter_elapsed_seconds"] for b in report["branches"].values())
            <= report["resources"]["elapsed_seconds"], "Serial adapter times exceed the worker timer")
    require(report["outcome"] == outcome(report["branches"]), "Measured task outcomes differ")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.execute:
        run(args.output, args.archive)
    if args.execute or args.verify:
        report = verify(args.output, args.archive)
        print(json.dumps({"verified_report_id": report["report_id"], "outcome": report["outcome"], "branches": {
            name: {key: item[key] for key in ("adapter_elapsed_seconds", "payload_storage")}
            for name, item in report["branches"].items()}}))
    else:
        binding, partition, _ = inputs(args.archive)
        print(json.dumps({"nodes": binding["node_ids"], "original_training_rows": partition["partition_rows"]["train"],
                          "balanced_training_rows": partition["d18"]["balanced_training_rows"], "fits_executed": 0}))


if __name__ == "__main__":
    main()
