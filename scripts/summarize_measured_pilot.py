"""Read-only resource accounting for explicitly selected measured pilot workers.

The report verifies reference, repeatability and representative training-seed
measurements. The complete resource gate also requires final bootstrap timing.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.run import configure_cpu
configure_cpu(6)

from research.artifacts import ArtifactIntegrityError, ArtifactStore, canonical_hash
from research.campaign import verify_manifest, _write_immutable
from scripts.resource_monitor import logical_storage
from scripts.run_measured_pilot import (
    REPRESENTATIVE_SEEDS, REPRESENTATIVE_SYSTEMS, SOURCES, expected_attempts,
    is_representative_fit, read, select_cell, sha,
)

DATASETS = frozenset({"adult", "compas", "german", "taiwan"})
ARCHIVED_WRAPPER_PATH = Path("artifacts/source-snapshots/reference-ad86ad3675c4e2de.zip")
ARCHIVED_WRAPPER_SHA256 = "4f5b9f8bf3313c5efaeddbc04e50360b1770480ad56d7eeb54548a4f13ad4346"


def _require(condition, message):
    if not condition:
        raise ArtifactIntegrityError(message)


def _number(value, name, *, integer=False, positive=False):
    valid_type = type(value) is int if integer else type(value) in (int, float)
    _require(valid_type and math.isfinite(value) and (value > 0 if positive else value >= 0),
             f"Invalid resource value: {name}")
    return value


def _archived_source_hashes(root):
    archive = root/ARCHIVED_WRAPPER_PATH
    _require(archive.is_file() and sha(archive) == ARCHIVED_WRAPPER_SHA256,
             "Historical measurement source archive is missing or its checksum differs")
    with ZipFile(archive) as snapshot:
        return {name: hashlib.sha256(snapshot.read(name)).hexdigest() for name in SOURCES}


def _representative_timings(stages, nodes):
    observations = defaultdict(dict)
    missing = {(dataset, seed): set(REPRESENTATIVE_SYSTEMS)
               for dataset in DATASETS for seed in REPRESENTATIVE_SEEDS}
    for row in stages:
        if (row["repeat_id"] != 0 or row["execution"] != "new" or row["status"] != "success"
                or not is_representative_fit(nodes[row["node_id"]])):
            continue
        dataset, system, seed = row["dataset"], row["system"], row["training_seed"]
        observed_seeds = observations[(dataset, system)]
        _require(seed not in observed_seeds, "Multiple fresh repeat-zero timings for one dataset, system and seed")
        observation = {"training_seed": seed, "elapsed_seconds": row["saved_stage_elapsed_seconds"],
                       "logical_bytes": row["storage"]["logical_bytes"]}
        if "eg_internal_fit_count" in row:
            observation["eg_internal_fit_count"] = row["eg_internal_fit_count"]
        observed_seeds[seed] = observation
        if seed in REPRESENTATIVE_SEEDS:
            missing[(dataset, seed)].remove(system)

    timings = []
    for (dataset, system), by_seed in sorted(observations.items()):
        fits = [by_seed[seed] for seed in sorted(by_seed)]
        elapsed = [fit["elapsed_seconds"] for fit in fits]
        timings.append({"dataset": dataset, "system": system, "observations": fits,
                        "elapsed_range_seconds": max(elapsed)-min(elapsed) if len(fits) > 1 else None})
    required = len(DATASETS)*len(REPRESENTATIVE_SEEDS)*len(REPRESENTATIVE_SYSTEMS)
    coverage = {"required": required,
                "fresh_successful": required-sum(len(systems) for systems in missing.values()),
                "missing": [{"dataset": dataset, "training_seed": seed, "systems": sorted(systems)}
                            for (dataset, seed), systems in sorted(missing.items()) if systems]}
    return timings, coverage


def _resource_checks(resources, controller_seconds):
    _require(resources.get("schema_version") == 1 and resources.get("status") == "passed"
             and resources.get("errors") == [], "Resource measurement did not pass")
    for key in ("elapsed_seconds", "cpu_seconds", "max_sample_gap_seconds"):
        _number(resources[key], key)
    for key in ("native_lifetime_peak_resident_bytes", "native_lifetime_peak_private_commit_bytes",
                "sampled_interval_peak_resident_bytes", "sample_count"):
        _number(resources[key], key, integer=True, positive=True)
    _require(resources["elapsed_seconds"] <= controller_seconds,
             "Worker elapsed time exceeds its enclosing controller time")
    _require(resources["sampled_interval_peak_resident_bytes"] <= resources["native_lifetime_peak_resident_bytes"],
             "Sampled RSS exceeds reported lifetime peak")
    for key in ("baseline", "final"):
        snapshot = resources[key]
        _number(snapshot["resident_bytes"], f"{key} resident bytes", integer=True, positive=True)
        _number(snapshot["cpu_seconds"], f"{key} CPU seconds")
        _number(snapshot["pid"], f"{key} process ID", integer=True, positive=True)
        _require(isinstance(snapshot["creation_filetime_100ns"], str)
                 and snapshot["creation_filetime_100ns"].isdigit(), "Missing process creation identity")
        _require(snapshot["resident_bytes"] <= resources["native_lifetime_peak_resident_bytes"],
                 "Endpoint RSS exceeds reported lifetime peak")
    _require(resources["baseline"]["pid"] == resources["final"]["pid"]
             and resources["baseline"]["creation_filetime_100ns"] == resources["final"]["creation_filetime_100ns"],
             "Resource process identity changed")
    expected_cpu = resources["final"]["cpu_seconds"]-resources["baseline"]["cpu_seconds"]
    _require(expected_cpu >= 0 and abs(resources["cpu_seconds"]-expected_cpu) <= 1e-9,
             "Interval CPU time differs from process endpoint counters")
    for key in ("native_lifetime_peak_resident_bytes", "native_lifetime_peak_private_commit_bytes"):
        initial = _number(resources["baseline"][key], f"baseline {key}", integer=True, positive=True)
        final = _number(resources["final"][key], f"final {key}", integer=True, positive=True)
        _require(initial <= final == resources[key], "Native lifetime peak differs from process endpoint counters")


def summarize_measurements(manifest_path, measurement_directories, *, root=ROOT):
    """Verify source-bound resource evidence and summarize observed fit timings."""
    manifest_path, root = Path(manifest_path).resolve(), Path(root).resolve()
    manifest = read(manifest_path)
    verify_manifest(manifest, root=root)
    directories = [Path(path).resolve() for path in measurement_directories]
    if not directories or len(set(directories)) != len(directories):
        raise ValueError("Supply one or more unique, explicit measurement directories")
    nodes = {node["node_id"]: node for node in manifest["nodes"]}
    cells, stages, seen_new, unique_storage, complete_reference = [], [], set(), {}, set()
    seen_workers = set()
    measured_source_hashes = {relative: sha(root/relative) for relative in SOURCES}
    archived_sources = None
    for directory in directories:
        _require(directory.is_dir() and not directory.is_symlink(), "Measurement directory is absent or a symlink")
        exit_record = read(directory/"exit.json")
        _require(exit_record["returncode"] == 0, "Worker did not finish successfully")
        for name, key in (("request.json", "request_sha256"), ("measurement.json", "measurement_sha256"),
                          ("worker.log", "worker_log_sha256")):
            _require(sha(directory/name) == exit_record[key], f"Measurement evidence checksum differs: {name}")
        request, measured = read(directory/"request.json"), read(directory/"measurement.json")
        _require(measured.get("schema_version") == 1 and measured.get("kind") == "measured_pilot_cell"
                 and measured.get("status") == "measured", "Worker measurement is incomplete or failed")
        _require(measured["request"] == request, "Measurement/request contents differ")
        source_hashes = request["measurement_sources_sha256"]
        historical = source_hashes != measured_source_hashes
        if historical:
            if archived_sources is None:
                archived_sources = _archived_source_hashes(root)
            _require(source_hashes == archived_sources, "Measurement source binding differs from verified wrappers")
            _require(request["scope"] in {"reference", "g"} and "training_seed" not in request,
                     "Historical wrapper only selected reference/G workers at implicit training seed 1000")
            training_seed = 1000
        else:
            training_seed = request.get("training_seed")
            _require(type(training_seed) is int, "Current measurement request requires an explicit integer training seed")
        _require(request["manifest_sha256"] == sha(manifest_path)
                 and Path(request["manifest_path"]).resolve() == manifest_path, "Manifest evidence binding differs")
        _require(sha(request["gate_path"]) == request["gates_sha256"], "Gate evidence checksum differs")
        _require(request["execution_mode"] == "pilot" and request["threads"] == 6,
                 "Measurement is not a six-thread pilot worker")
        for key in ("manifest_id", "environment_id", "registry_sha256"):
            _require(measured[key] == manifest[key], f"Measurement {key} differs")
        _require(measured["code_and_config_sha256"] == manifest["provenance"]["code_and_config_sha256"],
                 "Measurement scientific source binding differs")
        targets, counts = select_cell(manifest, request["dataset"], request["repeat_id"], request["scope"], training_seed)
        _require(request["targets"] == targets and request["counts"] == counts, "Measured selection differs from reviewed cell")
        attempts = expected_attempts(manifest, targets)
        store_path = Path(request["store_path"]).resolve()
        _require(store_path.is_dir() and not store_path.is_symlink(), "Scientific store is absent or a symlink")
        summary_path = Path(measured["summary"]["path"]).resolve()
        _require(summary_path.parent == store_path and sha(summary_path) == measured["summary"]["sha256"],
                 "Summary path or checksum differs")
        summary = read(summary_path)
        _require(summary_path.name == f"summary-{canonical_hash(summary)[:16]}.json", "Summary identity differs")
        _require(summary["schema_version"] == 1 and summary["purpose"] == "pilot"
                 and summary["manifest_id"] == manifest["manifest_id"]
                 and summary["gates_sha256"] == request["gates_sha256"]
                 and summary["requested"] == targets, "Summary request binding differs")
        _require([row["node_id"] for row in summary["runs"]] == targets
                 and [row["node_id"] for row in measured["stages"]] == targets,
                 "Summary/measurement stage inventory differs")
        controller_seconds = _number(exit_record["controller_elapsed_seconds"], "controller elapsed")
        resources = measured["resources"]
        _resource_checks(resources, controller_seconds)
        worker_identity = (resources["baseline"]["pid"], resources["baseline"]["creation_filetime_100ns"])
        _require(worker_identity not in seen_workers, "Duplicate worker measurement identity")
        seen_workers.add(worker_identity)
        store, cell_stages = ArtifactStore(store_path), []
        for saved, observation in zip(summary["runs"], measured["stages"]):
            node_id = observation["node_id"]
            attempt, node = attempts[node_id], nodes[node_id]
            path = store_path/attempt["run_id"]
            record = store.lookup(attempt["identity"])
            _require(record is not None, "Scientific artifact is missing")
            _require({key: value for key, value in saved.items() if key != "node_id"} == record,
                     "Summary differs from verified artifact")
            expected_fields = {"run_id": record["run_id"], "kind": node["kind"], "status": record["status"],
                "saved_stage_elapsed_seconds": record["elapsed_seconds"], "status_sha256": sha(path/"status.json"),
                "storage": logical_storage(path), "failure_class": read(path/"failure.json")["diagnostics"].get("failure_class")
                    if record["status"] == "failed" else None}
            _require(all(observation.get(key) == value for key, value in expected_fields.items()),
                     "Measured stage differs from immutable artifact")
            execution = observation.get("execution")
            _require(execution in {"new", "reused"}, "Missing new/reused measurement classification")
            samples = observation.get("resource_samples")
            if execution == "new":
                _require(record["run_id"] not in seen_new, "Duplicate new measurement for the same scientific attempt")
                seen_new.add(record["run_id"])
            else:
                _require(samples is None, "Reused stage cannot have fresh training resource samples")
            if samples is not None:
                _number(samples["sample_count"], "stage samples", integer=True, positive=True)
                peak = _number(samples["sampled_peak_process_resident_bytes"], "stage process RSS", integer=True, positive=True)
                _require(peak <= resources["native_lifetime_peak_resident_bytes"], "Stage RSS exceeds worker lifetime peak")
                first = _number(samples["first_observed_offset_seconds"], "first sample")
                last = _number(samples["last_observed_offset_seconds"], "last sample")
                _require(first <= last <= resources["elapsed_seconds"], "Stage sample offsets are outside the worker")
            unique_storage[record["run_id"]] = expected_fields["storage"]
            row = {"measurement_directory": str(directory), "node_id": node_id, **expected_fields,
                   "dataset": request["dataset"], "training_seed": training_seed,
                   "repeat_id": request["repeat_id"], "execution": execution,
                   "system": node["spec"].get("system"), "resource_samples": samples}
            if node["kind"] == "fit" and node["spec"].get("system", "").startswith("EG-") and record["status"] == "success":
                diagnostics = read(path/"diagnostics.json")
                row["eg_internal_fit_count"] = _number(diagnostics["internal_fit_count"], "EG internal fits", integer=True)
                row["eg_internal_dummy_fit_count"] = _number(diagnostics["internal_dummy_fit_count"], "EG dummy fits", integer=True)
                row["eg_iterations"] = _number(diagnostics["iterations"], "EG iterations", integer=True, positive=True)
            stages.append(row)
            cell_stages.append(row)
        outcomes = dict(Counter(row["status"] for row in cell_stages))
        _require(outcomes == measured["scientific_outcomes"], "Scientific outcome counts differ")
        fresh = [row for row in cell_stages if row["execution"] == "new"]
        _require(sum(row["saved_stage_elapsed_seconds"] for row in fresh) <= resources["elapsed_seconds"]+1e-6,
                 "New sequential stage time exceeds measured worker time")
        if len(fresh) == len(targets) and request["scope"] == "reference":
            complete_reference.add(request["dataset"])
        cells.append({"directory": str(directory), "dataset": request["dataset"], "repeat_id": request["repeat_id"],
            "training_seed": training_seed, "source_snapshot_sha256": ARCHIVED_WRAPPER_SHA256 if historical else None,
            "scope": request["scope"], "file_sha256": {name: sha(directory/name) for name in (
                "request.json", "measurement.json", "worker.log", "exit.json")},
            "summary": measured["summary"], "measurement_sources_sha256": request["measurement_sources_sha256"],
            "gates_sha256": request["gates_sha256"], "counts": counts, "scientific_outcomes": outcomes,
            "execution_counts": dict(Counter(row["execution"] for row in cell_stages)),
            "controller_elapsed_seconds": controller_seconds, "worker_elapsed_seconds": resources["elapsed_seconds"],
            "worker_cpu_seconds": resources["cpu_seconds"],
            "new_stage_elapsed_seconds": sum(row["saved_stage_elapsed_seconds"] for row in fresh),
            "reused_saved_stage_elapsed_seconds": sum(row["saved_stage_elapsed_seconds"] for row in cell_stages if row["execution"] == "reused"),
            "native_lifetime_peak_resident_bytes": resources["native_lifetime_peak_resident_bytes"],
            "native_lifetime_peak_private_commit_bytes": resources["native_lifetime_peak_private_commit_bytes"],
            "sampled_interval_peak_resident_bytes": resources["sampled_interval_peak_resident_bytes"],
            "sample_count": resources["sample_count"], "max_sample_gap_seconds": resources["max_sample_gap_seconds"],
            "host_before": resources["host_before"], "host_after": resources["host_after"],
            "measurement_file_storage": logical_storage(directory)})
    fresh = [row for row in stages if row["execution"] == "new"]
    verified_reference = {cell["dataset"] for cell in cells if cell["scope"] == "reference"}
    timings, representative_coverage = _representative_timings(stages, nodes)
    remaining = []
    if verified_reference != DATASETS:
        remaining.append("verified reference workers for remaining datasets")
    if representative_coverage["missing"]:
        remaining.append("remaining fresh successful ADB/EG/TabNet fits at training seeds 1001 and 1002")
    remaining.append("final-analysis bootstrap timing and its verified statistics implementation")
    report = {"schema_version": 1, "kind": "runtime_memory_storage_pilot", "status": "incomplete",
        "manifest_id": manifest["manifest_id"], "manifest_path": str(manifest_path), "manifest_sha256": sha(manifest_path),
        "registry_sha256": manifest["registry_sha256"], "environment_id": manifest["environment_id"],
        "code_and_config_sha256": manifest["provenance"]["code_and_config_sha256"],
        "summarizer_sha256": sha(Path(__file__)), "current_binding_verified": True,
        "coverage": {"verified_reference_datasets": sorted(verified_reference),
                     "missing_verified_reference_datasets": sorted(DATASETS-verified_reference),
                     "complete_new_reference_datasets": sorted(complete_reference),
                     "missing_complete_new_reference_datasets": sorted(DATASETS-complete_reference),
                     "representative_fits": representative_coverage},
        "representative_timing": timings,
        "remaining_gate_evidence": remaining,
        "measurement_scope": {"memory": "maximum observed worker lifetime RSS/commit; never sum peaks or call them stage-exclusive",
            "stage_samples": "process RSS while stage status was running; retained allocations included; sampled lower bound with uncertain boundaries",
            "null_samples": "stage not observed; no zero-memory inference",
            "time": "controller/worker wall time includes imports, gates and verification; saved stage time excludes some artifact finalization",
            "cpu": "process CPU seconds summed across threads; child processes excluded",
            "storage": "logical file payload bytes; unique scientific runs counted once; not allocated disk bytes",
            "reuse": "reused saved durations are historical and never added to fresh stage time",
            "representative_timing": "fresh successful main-recipe repeat-zero parent durations; ranges span the observed seeds and include host timing variability",
            "eg_counts": "sum recorded successful-fit oracle counts; failed EG attempts with unavailable counts remain explicitly unknown",
            "forecast": "no full-campaign runtime or storage extrapolation"},
        "totals": {"measurement_count": len(cells), "unique_stage_count": len(unique_storage),
            "new_stage_count": len(fresh), "reused_stage_observations": len(stages)-len(fresh),
            "new_parent_fit_count": sum(row["kind"] == "fit" for row in fresh),
            "new_stage_elapsed_seconds": sum(row["saved_stage_elapsed_seconds"] for row in fresh),
            "new_parent_elapsed_seconds": sum(row["saved_stage_elapsed_seconds"] for row in fresh if row["kind"] == "fit"),
            "new_eg_internal_fit_count": sum(row.get("eg_internal_fit_count", 0) for row in fresh),
            "new_eg_attempts_with_unknown_internal_fit_count": sum(row["kind"] == "fit"
                and (row["system"] or "").startswith("EG-") and "eg_internal_fit_count" not in row for row in fresh),
            "controller_elapsed_seconds_sum": sum(row["controller_elapsed_seconds"] for row in cells),
            "maximum_observed_worker_peak_resident_bytes": max(row["native_lifetime_peak_resident_bytes"] for row in cells),
            "maximum_observed_worker_peak_private_commit_bytes": max(row["native_lifetime_peak_private_commit_bytes"] for row in cells),
            "unique_stage_logical_bytes": sum(row["logical_bytes"] for row in unique_storage.values()),
            "unique_stage_file_count": sum(row["file_count"] for row in unique_storage.values())},
        "cells": cells, "stages": stages, "fit_calls": 0, "gate_ledger_modified": False}
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--measurement", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize_measurements(args.manifest, args.measurement)
    _write_immutable(args.output, report)
    import json
    print(json.dumps({"status": report["status"], "report": str(args.output),
                      "coverage": report["coverage"], "totals": report["totals"]}, indent=2))


if __name__ == "__main__":
    main()
