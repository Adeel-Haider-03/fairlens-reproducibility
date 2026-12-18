"""Estimate the registered campaign on the measured CPU host without executing any node."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import mean, median

from research.artifacts import canonical_hash
from scripts.run_measured_pilot import ROOT, read, sha, write_new


PHASE = ROOT / "docs/phase2"
GATE_CHECK = PHASE / "campaign_gate_check_after_legacy_accounting_2026-11-21.json"
GATE_CHECK_SHA = "864b81d7727d1156c8e0d02795bd048023b62b25e7be5f5cbe4307ea5e10c11b"
MANIFEST = ROOT / "data/prepared/campaign/manifest-0b2a403dd197c243.json"
SOURCES = ("estimate_campaign_resources", "campaign_training_cost", "campaign_storage_cost", "campaign_statistics_cost")
CONTROLLED = {"fit", "postprocess_fit", "prediction", "policy"}
CONTEXT_FIELDS = ("dataset", "split_manifest_id", "encoding", "include_protected", "training_seed", "repeat_id")
CONTINGENCY = 0.50


def worker_cost(nodes, pilot):
    """Budget launches by bound context and the maximum observed pilot batch size."""
    contexts = Counter()
    context_by_id = {}
    for node in nodes:
        if node["kind"] not in CONTROLLED:
            continue
        context = node["context"]
        key = tuple(context[field] for field in CONTEXT_FIELDS)
        if (context["threads"] != 6 or node["node_id"] in context_by_id
                or any(context_by_id.get(parent) != key for parent in node["dependencies"])):
            raise ValueError("Unexpected worker thread count, duplicate stage or cross-context dependency")
        context_by_id[node["node_id"]] = key
        contexts[key] += 1

    residuals = []
    batch_sizes = []
    for cell in pilot["cells"]:
        seconds = cell["controller_elapsed_seconds"] - cell["new_stage_elapsed_seconds"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Stage timers exceed the enclosing worker duration")
        residuals.append(seconds)
        batch_sizes.append(sum(cell["counts"].values()))
    max_batch = max(batch_sizes)
    batches = sum(math.ceil(size / max_batch) for size in contexts.values())
    by_dataset = Counter()
    for context, size in contexts.items():
        by_dataset[context[0]] += size
    packed_batches = sum(math.ceil(size / max_batch) for size in by_dataset.values())
    return {
        "measured_workers": len(residuals),
        "measured_batch_sizes": sorted(set(batch_sizes)),
        "residual_seconds_per_worker": {"min": min(residuals), "median": median(residuals),
                                       "mean": mean(residuals), "max": max(residuals)},
        "controlled_nodes": sum(contexts.values()), "contexts": len(contexts),
        "context_size_distribution": {str(size): count for size, count in sorted(Counter(contexts.values()).items())},
        "scenario_stage_cap_per_batch": max_batch, "scenario_launches": batches,
        "scenario_residual_seconds": batches * mean(residuals),
        "uncapped_one_worker_per_context_seconds": len(contexts) * mean(residuals),
        "dataset_packed_launches": packed_batches, "dataset_packed_residual_seconds": packed_batches * mean(residuals),
        "notes": [
            "One fresh serial worker per dataset, split, encoding, protected-feature setting, training seed and repeat. Partition each context in dependency order into batches no larger than the largest measured worker. Shared stages run once.",
            "Use mean controller elapsed minus freshly executed stage times per launch. This includes verification, startup, artifact reads and writes, and pilot instrumentation. Two cache hits had no new stage time. No further multiplier for six threads.",
            "The batch cap is a planning choice. Time outside stage timers varies with batch size, storage speed, environment checks, cache reuse and host load. Legacy workflows and analysis launches are outside this charge.",
            "In the alternative scenario, fill batches in dependency order within a dataset, allowing different training contexts to share a worker under the same size cap. The residual per launch is held fixed to isolate the effect of batching.",
        ],
    }


def schedule(stage_seconds, worker_seconds, analysis_seconds):
    components = {"controlled_stage_seconds": stage_seconds, "controlled_worker_residual_seconds": worker_seconds,
                  "selected_experiment_a_bootstrap_seconds": analysis_seconds}
    if any(not math.isfinite(value) or value < 0 for value in components.values()):
        raise ValueError("Invalid schedule component")
    subtotal = sum(components.values())
    return {**components, "subtotal_seconds": subtotal, "contingency_fraction": CONTINGENCY,
            "subtotal_with_contingency_seconds": subtotal * (1 + CONTINGENCY),
            "full_campaign_seconds": None}


def build_estimate():
    from scripts.campaign_statistics_cost import statistics_cost
    from scripts.campaign_storage_cost import estimate_storage_memory
    from scripts.campaign_training_cost import estimate_controlled_stages

    sources = {}

    def checked(path, expected):
        if sha(path) != expected:
            raise ValueError(f"Evidence checksum differs: {path}")
        sources[path.relative_to(ROOT).as_posix()] = expected
        return read(path)

    check = checked(GATE_CHECK, GATE_CHECK_SHA)
    manifest = checked(MANIFEST, check["manifest_sha256"])
    ledger = checked(ROOT / check["checked_ledger"]["path"], check["checked_ledger"]["sha256"])
    refs = ledger["evidence"]
    legacy = checked(PHASE / refs["legacy_accounting"]["path"], refs["legacy_accounting"]["sha256"])
    bootstrap_path = PHASE / refs["runtime_memory_storage_pilot"]["path"]
    bootstrap = checked(bootstrap_path, refs["runtime_memory_storage_pilot"]["sha256"])
    training_ref = bootstrap["training_resource_audit"]
    pilot = checked(ROOT / training_ref["path"], training_ref["sha256"])
    cells = [checked(bootstrap_path.parent / cell["path"], cell["sha256"]) for cell in bootstrap["cells"]]
    for item in (check, legacy, bootstrap, pilot):
        if any(item[field] != manifest[field] for field in ("manifest_id", "environment_id", "registry_sha256")):
            raise ValueError("Evidence refers to another bound campaign")
    nodes = manifest["nodes"]
    counts = Counter(node["kind"] for node in nodes)
    if (set(counts) != CONTROLLED | {"legacy_task", "legacy_fit"}
            or counts["legacy_task"] != legacy["workload"]["totals"]["main_tasks"]
            or counts["legacy_fit"] != legacy["workload"]["totals"]["d18_tasks"]
            or check["accounting_report_id"] != legacy["report_id"]):
        raise ValueError("Legacy accounting and bound campaign disagree")

    training = estimate_controlled_stages(manifest, pilot)
    memory_storage = estimate_storage_memory(manifest, pilot, bootstrap, bootstrap_cells=cells)
    statistics = statistics_cost(manifest, bootstrap, bootstrap_path.parent)
    workers = worker_cost(nodes, pilot)
    if training["total"]["registered"] != workers["controlled_nodes"]:
        raise ValueError("Training and scheduling disagree on controlled stage count")
    timings = schedule(training["total"]["from_scratch_seconds"]["central"], workers["scenario_residual_seconds"],
                       statistics["a_linear_time_scenarios"]["with_four_active_rw_rf_guards_30_seed_seconds_across_four_datasets"])
    packed = schedule(timings["controlled_stage_seconds"], workers["dataset_packed_residual_seconds"],
                      timings["selected_experiment_a_bootstrap_seconds"])
    report = {
        "schema_version": 1, "kind": "campaign_resource_estimate", "basis": "gross_serial_reference_scenario",
        "manifest_id": manifest["manifest_id"], "environment_id": manifest["environment_id"],
        "registry_sha256": manifest["registry_sha256"], "source_evidence_sha256": sources,
        "estimator_files_sha256": {f"scripts/{name}.py": sha(ROOT / "scripts" / f"{name}.py") for name in SOURCES},
        "configured_threads": 6, "concurrent_workers": 1, "planned_gpu_hours": 0,
        "registered_nodes": dict(counts), "controlled_stages": training, "worker_scheduling": workers,
        "storage_and_memory": memory_storage, "statistics": statistics, "schedule": timings,
        "alternative_schedule_within_dataset": packed,
        "legacy": {"workload": legacy["workload"]["totals"], "by_dataset": legacy["workload"]["by_dataset"],
                   "ceo": legacy["ceo_accounting"], "elapsed_seconds": None, "storage_bytes": None,
                   "peak_memory_bytes": None},
        "scope": [
            "Gross cost of reproducing controlled stages once with this batching policy. Existing audited stage timings enter once. This is not an estimate of the remaining queued work.",
            "Use elapsed time for one six-thread Windows CPU worker. The 50% scheduling contingency applies once to the priced workload. Unknown scientific work needs its own cost before contingency.",
            "Legacy fitting, calibration, oversampling, retries and artifact storage await a compatibility runner. The original tag comparison and dashboard extras are separate optional runs.",
            "No elapsed time for preparing the inputs, untimed analyses, release production or cross-machine validation is included. Total wall time, disk capacity and maximum RAM for the full campaign remain unknown.",
        ],
        "remaining_gate_blockers_at_checkpoint": check["remaining_blockers"], "campaign_launched": False,
        "fit_calls": 0,
    }
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="write a new gross resource estimate")
    mode.add_argument("--verify", type=Path, help="recalculate and compare every saved field")
    args = parser.parse_args()
    report = build_estimate()
    if args.verify:
        if read(args.verify) != report:
            raise ValueError("Saved estimate differs from the source-bound calculation")
    else:
        write_new(args.output, report)
    hours = report["schedule"]["subtotal_with_contingency_seconds"] / 3600
    print(f"Reference scheduling subtotal with contingency: {hours:.2f} wall hours. Report {report['report_id']}.")


if __name__ == "__main__":
    main()
