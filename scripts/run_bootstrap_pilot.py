"""Time the final paired bootstrap on verified pilot artifacts, with test comparisons masked."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import io
import math
from pathlib import Path
import time
import unittest

from research.run import configure_cpu

configure_cpu(6)

import numpy as np

from research.artifacts import ArtifactStore, canonical_hash
from research.campaign import verify_manifest
from research.data import load_dataset
from research.splits import split_indices
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from scripts.paired_statistics import PredictionRun, bootstrap_runs
from scripts.resource_monitor import ResourceMonitor
from scripts.run_measured_pilot import ROOT, expected_attempts, is_representative_fit, read, sha, write_new
from scripts.summarize_measured_pilot import _resource_checks


DATASETS = ("german", "compas", "taiwan", "adult")
ARMS = ("RW-TabNet", "B-TabNet")
SEEDS = (1000, 1001, 1002)
BOOTSTRAP_SEED = 4000
REPLICATES = 10_000
TRAINING_AUDIT = ROOT / "docs/phase2/representative_seed_timing_2026-11-21.json"
TRAINING_AUDIT_SHA256 = "d9cb0c430ed300382aa83893d695b05d48560580455c2809f69db9a5c5da00bd"
MANIFEST = ROOT / "data/prepared/campaign/manifest-0b2a403dd197c243.json"
STORE = ROOT / "artifacts/phase2-eg-contract"
FIXTURE_MODULES = ("tests.test_paired_statistics", "tests.test_bootstrap_metrics",
                   "tests.test_bootstrap_pilot", "tests.test_evaluation")
TOOL_FILES = ("scripts/run_bootstrap_pilot.py", "scripts/paired_statistics.py", "scripts/bootstrap_metrics.py",
              "scripts/run_measured_pilot.py", "scripts/resource_monitor.py", "scripts/summarize_measured_pilot.py")
DESIGN = {"schema_version": 1, "kind": "runtime_memory_storage_pilot", "status": "passed",
          "contrast": "RW-TabNet minus B-TabNet, deliberately matched within dataset, split and training seed",
          "training_seeds": list(SEEDS), "bootstrap_seed": BOOTSTRAP_SEED, "replicates_per_view": REPLICATES,
          "test_comparisons_masked": True, "refits": 0, "threads": 6}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reviewed_selection(manifest, training):
    """Resolve each arm from the bound A graph and the existing resource audit."""
    candidates = {}
    for node in manifest["nodes"]:
        c = node.get("context") or {}
        spec = node["spec"]
        if (c.get("dataset") not in DATASETS or c.get("repeat_id") != 0
                or c.get("training_seed") not in SEEDS or c.get("include_protected") is not True
                or c.get("encoding") != "onehot" or spec.get("split_seed") != 2000
                or spec.get("system") not in ARMS or not is_representative_fit(node)):
            continue
        key = (c["dataset"], c["training_seed"], spec["system"])
        require(key not in candidates and not node["blocked_by"] and not node["dependencies"],
                "Ambiguous, blocked or dependent TabNet parent")
        candidates[key] = node
    wanted = {(d, s, a) for d in DATASETS for s in SEEDS for a in ARMS}
    require(set(candidates) == wanted, "Incomplete reviewed dataset, seed or arm coverage")
    attempts = expected_attempts(manifest, [n["node_id"] for n in candidates.values()])
    inventory = {row["node_id"]: row for row in training["stages"]}
    require(len(inventory) == len(training["stages"]), "Ambiguous audited stage")
    selected = {}
    for key, node in candidates.items():
        attempt = attempts[node["node_id"]]
        observed = inventory[node["node_id"]]
        require(observed["run_id"] == attempt["run_id"] and observed["status"] == "success"
                and observed["execution"] == "new" and observed["kind"] == "fit"
                and observed["repeat_id"] == 0
                and (observed["dataset"], observed["training_seed"], observed["system"]) == key,
                "Parent does not match the verified fresh fit")
        selected[key] = (attempt, observed["status_sha256"])
    return selected


def align_test_output(arrays, ids, truth, groups):
    """Align to the split by unique sample ID and independently verify truth and group."""
    saved = arrays["test_sample_ids"]
    require(saved.ndim == 1 and saved.dtype.kind == "U" and saved.size == len(ids)
            and len(set(saved)) == len(ids) and set(saved) == set(ids), "Test sample IDs differ from split")
    pos = {name: i for i, name in enumerate(saved)}
    order = [pos[name] for name in ids]
    aligned = {}
    for field in ("y_true", "groups", "labels", "scores"):
        values = arrays["test_" + field]
        require(values.shape == saved.shape, "Malformed test array")
        aligned[field] = values[order]
    require(np.array_equal(aligned["y_true"], truth) and np.array_equal(aligned["groups"], groups),
            "Held-out truth or group differs from the verified sample IDs")
    return aligned["labels"], aligned["scores"]


def load_arms(dataset, selected):
    data = load_dataset(dataset, root=ROOT)
    ctx = selected[dataset, SEEDS[0], ARMS[0]][0]["identity"]["context"]
    split_path = ROOT / ctx["split_path"]
    require(sha(split_path) == ctx["split_file_sha256"], "Split file checksum differs")
    split = read(split_path)
    require(split["manifest_id"] == ctx["split_manifest_id"] and split["split_id"] == "s0",
            "Wrong split for paired bootstrap")
    indices = split_indices(split, data)["test"]
    ids, truth, groups, entities = (np.asarray(a)[indices] for a in
                                     (data.sample_ids, data.labels, data.groups, data.entity_ids))
    store = ArtifactStore(STORE)
    arms = {arm: [] for arm in ARMS}
    inputs = []
    for seed in SEEDS:
        for system in ARMS:
            attempt, status_sha = selected[dataset, seed, system]
            identity = attempt["identity"]
            require(identity["context"] == {**ctx, "training_seed": seed},
                    "Methods or seed blocks have incompatible data contexts")
            record = store.lookup(identity)
            require(record is not None and record["status"] == "success", "Saved fit unavailable")
            path = Path(record["path"])
            require(sha(path / "status.json") == status_sha, "Saved artifact differs from timing audit")
            with np.load(path / "predictions.npz", allow_pickle=False) as arrays:
                decisions, scores = align_test_output(arrays, ids, truth, groups)
            semantics = read(path / "diagnostics.json")["score_semantics"]["test"]
            require(semantics == "outcome_probability", "Unexpected TabNet score semantics")
            arms[system].append(PredictionRun(run_id=attempt["run_id"], block_id=str(seed),
                observation_ids=ids, y_true=truth, groups=groups, decisions=decisions, entity_ids=entities,
                scores=scores, score_semantics=semantics))
            inputs.append({"system": system, "training_seed": seed, "node_id": identity["node_id"],
                           "run_id": attempt["run_id"], "status_sha256": status_sha,
                           "predictions_sha256": record["checksums"]["predictions.npz"]})
    blocks = {}
    for entity, a, y in zip(entities, groups, truth, strict=True):
        blocks.setdefault(entity, set()).add((int(a), int(y)))
    counts = Counter(a * 2 + y for a, y in zip(groups.tolist(), truth.tolist()))
    population = {"test_rows": len(ids), "test_entities": len(blocks),
                  "mixed_stratum_entities": sum(len(cells) > 1 for cells in blocks.values()),
                  "observed_stratum_rows": {str(i): counts[i] for i in range(4)},
                  "split_sha256": ctx["split_file_sha256"], "split_manifest_id": ctx["split_manifest_id"]}
    return arms, inputs, population


def run_fixtures():
    suite = unittest.defaultTestLoader.loadTestsFromNames(FIXTURE_MODULES)
    transcript = io.StringIO()
    result = unittest.TextTestRunner(stream=transcript, verbosity=2).run(suite)
    require(result.testsRun > 0 and result.wasSuccessful() and not result.skipped, transcript.getvalue())
    return result.testsRun, transcript.getvalue()


def pilot_inputs():
    require(sha(TRAINING_AUDIT) == TRAINING_AUDIT_SHA256, "Cumulative training report checksum differs")
    training = read(TRAINING_AUDIT)
    require(training["report_id"] == canonical_hash({k: v for k, v in training.items() if k != "report_id"})
            and training["coverage"]["representative_fits"] == {"fresh_successful": 40, "missing": [], "required": 40}
            and set(training["coverage"]["verified_reference_datasets"]) == set(DATASETS),
            "Training resource pilot evidence is incomplete")
    require(training["manifest_sha256"] == sha(MANIFEST), "Bound manifest checksum differs")
    manifest = read(MANIFEST)
    verify_manifest(manifest, root=ROOT)
    binding = {k: training[k] for k in ("manifest_id", "registry_sha256", "environment_id",
                                         "code_and_config_sha256", "manifest_sha256")}
    require(all(binding[k] == manifest[k] for k in ("manifest_id", "registry_sha256", "environment_id"))
            and binding["code_and_config_sha256"] == manifest["provenance"]["code_and_config_sha256"],
            "Earlier training evidence has a different scientific binding")
    config = read(ROOT / "research/configs/experiments/paper.yaml")
    require(config["bootstrap_seed"] == BOOTSTRAP_SEED, "Bootstrap seed differs from the protocol")
    test_files = [f"{module.replace('.', '/')}.py" for module in FIXTURE_MODULES]
    binding["analysis_files_sha256"] = {p: sha(ROOT / p) for p in (*TOOL_FILES, *test_files)}
    return binding, reviewed_selection(manifest, training)


def measured_dataset(dataset, selection):
    arms, inputs, population = load_arms(dataset, selection)
    views = {}
    start_worker = time.perf_counter()
    with ResourceMonitor() as monitor:
        for view in ("fixed_test", "combined"):
            start = time.perf_counter()
            start_cpu = time.process_time()
            result = bootstrap_runs(arms[ARMS[0]], arms[ARMS[1]], pairing="matched", view=view,
                                    replicates=REPLICATES, seed=BOOTSTRAP_SEED)
            seconds = time.perf_counter() - start
            cpu = time.process_time() - start_cpu
            endpoints = result["endpoints"]
            require(set(endpoints) == set(ALL_ENDPOINTS), "Incomplete bootstrap endpoint inventory")
            validity = {name: entry["valid_replicates"] for name, entry in endpoints.items()}
            require(all(type(v) is int and 0 <= v <= REPLICATES
                        and v + endpoints[k]["undefined_replicates"] == REPLICATES for k, v in validity.items()),
                    "Invalid bootstrap replicate accounting")
            design = result["test_resampling"]
            expected_unit = "entity" if population["test_entities"] < population["test_rows"] else "row"
            require(design["observation_count"] == population["test_rows"] and
                    design["distinct_sampling_units"] == population["test_entities"] and
                    design["unit"] == ("fixed" if view == "fixed_test" else expected_unit),
                    "Resampling design differs from the verified dataset")
            views[view] = {"elapsed_seconds": seconds, "process_cpu_seconds": cpu,
                           "statistics_sha256": canonical_hash(result), "valid_replicates_by_endpoint": validity,
                           "test_resampling": design, "di_rate_cases_pooled_across_arms": result["di_rate_cases"]}
            print(f"{dataset} {view}: {REPLICATES} replicates, {seconds:.3f} seconds", flush=True)
    cell = {"dataset": dataset, "population": population, "inputs": inputs, "views": views,
            "resources": monitor.result, "monitored_workload_wall_seconds": time.perf_counter() - start_worker}
    check_cell_resources(cell)
    return cell


def check_cell_resources(cell):
    """Resource endpoints enclose both serial statistical calls on this process."""
    resources = cell["resources"]
    _resource_checks(resources, cell["monitored_workload_wall_seconds"])
    views = cell["views"]
    require(set(views) == {"fixed_test", "combined"}, "Both serial views are required")
    for key, resource_key in (("elapsed_seconds", "elapsed_seconds"), ("process_cpu_seconds", "cpu_seconds")):
        values = [view[key] for view in views.values()]
        require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values)
                and sum(values) <= resources[resource_key] + 1e-8, "Serial view times exceed process totals")
    require(all(v["elapsed_seconds"] > 0 for v in views.values()), "Empty timed interval")


def run(output):
    require(not output.exists(), "Choose a new output directory to preserve previous timings")
    binding, selected = pilot_inputs()
    count, transcript = run_fixtures()
    output.mkdir(parents=True, exist_ok=False)
    log = output / "fixture_tests.txt"
    log.write_text(transcript, encoding="utf-8")
    fixtures = {"schema_version": 1, "kind": "statistics_fixtures", "status": "passed", **binding,
                "modules": list(FIXTURE_MODULES), "tests_passed": count, "log_sha256": sha(log),
                "scope": "Paired resampling, scalar summaries, weighted binary/score metrics and artifact alignment on fixtures"}
    write_new(output / "statistics_fixtures.json", fixtures)
    print(f"{count} fixture tests passed. Timing verified saved outputs.", flush=True)
    cells = []
    for dataset in DATASETS:
        cell = measured_dataset(dataset, selected)
        path = output / f"{dataset}.json"
        write_new(path, cell)
        cells.append({"dataset": dataset, "path": path.name, "sha256": sha(path),
                      "view_elapsed_seconds": {v: item["elapsed_seconds"] for v, item in cell["views"].items()}})
    payload = {**DESIGN, **binding,
               "training_resource_audit": {"path": TRAINING_AUDIT.relative_to(ROOT).as_posix(),
                                           "sha256": TRAINING_AUDIT_SHA256},
               "statistics_fixtures_sha256": sha(output / "statistics_fixtures.json"),
               "completed_at": datetime.now(timezone.utc).isoformat(), "cells": cells,
               "timing_scope": "bootstrap call per view including metric preparation and percentile intervals; input verification excluded",
               "memory_scope": "one serial reference process; lifetime peaks include prior verification and allocations",
               "inference_scope": "representative three-seed workloads; no full-campaign results or cost forecast"}
    write_new(output / "runtime_memory_storage_pilot.json", {**payload, "report_id": canonical_hash(payload)})


def verify(output):
    """Recompute masked statistics from artifacts and check saved timings and evidence."""
    binding, selected = pilot_inputs()
    report = read(output / "runtime_memory_storage_pilot.json")
    fixtures_path = output / "statistics_fixtures.json"
    fixtures = read(fixtures_path)
    require(report["report_id"] == canonical_hash({k: v for k, v in report.items() if k != "report_id"})
            and all(record.get(k) == v for record in (report, fixtures) for k, v in binding.items())
            and canonical_hash({k: report.get(k) for k in DESIGN}) == canonical_hash(DESIGN)
            and fixtures["kind"] == "statistics_fixtures" and fixtures["status"] == "passed"
            and report["training_resource_audit"] == {"path": TRAINING_AUDIT.relative_to(ROOT).as_posix(),
                                                     "sha256": TRAINING_AUDIT_SHA256}
            and report["statistics_fixtures_sha256"] == sha(fixtures_path)
            and fixtures["log_sha256"] == sha(output / "fixture_tests.txt")
            and fixtures["modules"] == list(FIXTURE_MODULES), "Report or fixture binding differs")
    count, _ = run_fixtures()
    require(count == fixtures["tests_passed"], "Fixture coverage changed")
    require([c["dataset"] for c in report["cells"]] == list(DATASETS), "Incomplete dataset inventory")
    for cell in report["cells"]:
        dataset = cell["dataset"]
        path = output / f"{dataset}.json"
        require(cell["path"] == path.name and sha(path) == cell["sha256"], "Cell checksum differs")
        saved = read(path)
        check_cell_resources(saved)
        replay = measured_dataset(dataset, selected)
        require(all(saved[k] == replay[k] for k in ("dataset", "population", "inputs")),
                "Replayed input selection differs")
        require(set(saved["views"]) == set(replay["views"]) == set(cell["view_elapsed_seconds"])
                and saved["resources"]["status"] == "passed", "Invalid measurement")
        for view, original in saved["views"].items():
            seconds = original["elapsed_seconds"]
            require(0 < seconds <= saved["resources"]["elapsed_seconds"]
                    and seconds == cell["view_elapsed_seconds"][view] and original["process_cpu_seconds"] >= 0,
                    "Invalid recorded duration")
            require(all(original[k] == v for k, v in replay["views"][view].items()
                        if k not in ("elapsed_seconds", "process_cpu_seconds")), "Masked bootstrap replay differs")
    print("Verified fixture results, all input bindings, and all eight masked statistical digests.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--output-dir", type=Path, help="new directory for immutable evidence")
    actions.add_argument("--verify", type=Path, help="replay the saved evidence without writing files")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify.resolve())
    else:
        run(args.output_dir.resolve())


if __name__ == "__main__":
    main()
