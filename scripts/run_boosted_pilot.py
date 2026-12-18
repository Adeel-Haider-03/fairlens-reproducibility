"""Inspect, time or replay one corrected Adult XGBoost or LightGBM task at legacy seed 42."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib import import_module
import json
import os
from pathlib import Path
from time import perf_counter

# Establish the historical pilot's CPU environment before numerical imports.
from scripts.run_onehot_pilot import _write_measurement
from research.artifacts import ArtifactStore
from scripts.legacy_boosted_pilot_inputs import ARCHIVE, FAMILIES, inputs, prepare
from scripts.resource_monitor import ResourceMonitor, logical_storage
from scripts.run_measured_pilot import ROOT, read, sha, write_new
from scripts.verify_onehot_pilot import adb_child_resources, outcome


def default_output(family):
    if family not in FAMILIES:
        raise ValueError("Expected XGBoost or LightGBM")
    return ROOT / "artifacts" / f"phase2-legacy-adult-{family.lower()}42-onehot"


def validate_runtime(runtime, binding):
    """Verify the loaded library and configured native thread ceilings used by the named task."""
    family = binding["family"]
    pools = runtime["native_pools"]
    if (family not in FAMILIES or runtime["family"] != family or runtime["thread_settings"] != binding["thread_settings"]
            or runtime["library_version"] != binding["family_recipe"]["libraries"][family.lower()]
            or runtime["cuda_visible_devices"] != "-1" or binding["threads"] != 6):
        raise ValueError("Booster runtime differs from its bound family or CPU reference")
    if (not isinstance(pools, list) or not pools or
            not all(p["user_api"] in ("blas", "openmp") and isinstance(p["internal_api"], str) and p["internal_api"]
                    and isinstance(p["prefix"], str) and p["prefix"] and type(p["num_threads"]) is int
                    and 1 <= p["num_threads"] <= binding["threads"] for p in pools) or
            not any(p["user_api"] == "openmp" and p["num_threads"] == binding["threads"] for p in pools)):
        raise ValueError("Loaded native pools differ from the six-thread booster reference")


def boosted_runtime(binding):
    from threadpoolctl import threadpool_info
    family = binding["family"]
    library = import_module(family.lower())
    keys = ("user_api", "internal_api", "prefix", "num_threads")
    pools = [{k: entry[k] for k in keys} for entry in threadpool_info() if entry["user_api"] in ("openmp", "blas")]
    runtime = {"family": family, "library_version": library.__version__,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "thread_settings": binding["thread_settings"], "native_pools": pools}
    validate_runtime(runtime, binding)
    return runtime


def _measure_adapter(directory, family, prepared, context):
    import numpy as np
    from scripts.legacy_onehot import run_onehot
    from scripts.legacy_onehot_pipeline import verify_onehot_outputs
    from scripts.pilot_tree_memory import ProcessTreeMonitor
    from scripts.verify_boosted_pilot import timing_audit

    directory.mkdir()
    metadata = None
    try:
        with ((directory / "run.log").open("x", encoding="utf-8") as log,
              redirect_stdout(log), redirect_stderr(log), ProcessTreeMonitor() as tree):
            start = perf_counter()
            metadata, arrays = run_onehot(prepared, family)
            seconds = perf_counter() - start
    finally:
        # Preserve all returned stage dispositions even when observation or
        # post-fit validation fails. A failed timing attempt cannot be retried in place.
        if metadata is not None:
            write_new(directory / "stages.json", metadata)
            ArtifactStore._arrays(directory / "predictions.npz", arrays)
            del arrays
    child = adb_child_resources(metadata)
    tree_memory = tree.summary(child["pid"])
    with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
        metrics, scientific = verify_onehot_outputs(read(directory / "stages.json"), saved, *context)
    write_new(directory / "metrics.json", metrics)
    return {"adapter_elapsed_seconds": seconds, "audit": timing_audit(metadata, scientific),
            "adb_child_resources": child, "adapter_tree_memory": tree_memory,
            "payload_storage": logical_storage(directory),
            "checksums": {file.name: sha(file) for file in sorted(directory.iterdir())}}


def run(output, archive, family):
    if family not in FAMILIES:
        raise ValueError("Expected XGBoost or LightGBM")
    output, archive = Path(output), Path(archive)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError("This pilot attempt already exists. Use --verify for saved work.") from exc
    start = perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    monitor = None
    phase = "reference checks"
    try:
        monitor = ResourceMonitor().start()
        print(f"Checking the reference environment and the bound Adult {family} task", flush=True)
        binding = inputs(archive, family, live=True)
        if binding["family"] != family:
            raise ValueError("Bound family differs from the requested booster")
        write_new(output / "request.json", binding)
        runtime = boosted_runtime(binding)
        phase = "preparation"
        previous, data, spec, manifest, prepared = prepare(archive, binding)
        phase = "adapter and artifact audit"
        print(f"Running the corrected Adult {family} one-hot task at legacy seed 42", flush=True)
        measured = _measure_adapter(output / "payload", family, prepared, (previous, data, spec, manifest))
        phase = "measurement"
        resources = monitor.stop()
        if resources["status"] != "passed":
            raise ValueError("Worker resource measurement failed")
        report = {"schema_version": 1, "kind": "representative_boosted_onehot_legacy_timing", "protocol_frozen": False,
                  "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(), "binding": binding,
                  "boosted_runtime": runtime, "resources": resources, **measured, "outcome": outcome(measured["audit"]),
                  "measured_workload_seconds": perf_counter() - start,
                  "timing_scope": "Adapter time measures the one-hot task call. Workload time includes reference checks, booster runtime inspection, preparation, training, calibration, payload writes, checksums, in-worker replay and worker monitor shutdown. Final report serialization and independent replay follow this interval.",
                  "memory_scope": "Worker native peak spans the process lifetime through the last worker snapshot. Adapter polls sum the working sets of the worker and its live descendants. Shared pages may count more than once and peaks between polls may be missed. The ADB launcher's last live counters are recorded separately.",
                  "storage_scope": "Payload covers stages.json, predictions.npz, metrics.json and run.log. Total retained logical bytes also include request.json and measurement.json."}
        return _write_measurement(output, report)
    except BaseException as exc:
        resources = getattr(monitor, "result", None)
        if monitor is not None and resources is None:
            try:
                resources = monitor.stop()
            except Exception as stop_error:
                resources = {"status": "failed", "error": str(stop_error)}
        write_new(output / "interruption.json", {"phase": phase, "started_at": started,
                  "finished_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": perf_counter() - start,
                  "type": type(exc).__name__, "error": str(exc), "resources": resources})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="start a fresh attempt for the named family")
    action.add_argument("--verify", action="store_true", help="replay an existing attempt without fitting")
    parser.add_argument("--output", type=Path, help="attempt directory, defaults to the named family's timing store")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    output = args.output or default_output(args.family)
    if args.execute:
        report = run(output, args.archive, args.family)
    elif args.verify:
        from scripts.verify_boosted_pilot import verify
        report = verify(output, args.archive, args.family)
    else:
        binding = inputs(args.archive, args.family)
        print(json.dumps({**{k: binding[k] for k in ("node_id", "dataset", "family", "rung", "legacy_seed", "seed_roles")},
                          "output": str(output), "output_exists": output.exists(), "fits_executed": 0}))
        return
    print(json.dumps({"family": args.family, **{k: report[k] for k in
                      ("report_id", "outcome", "adapter_elapsed_seconds", "measured_workload_seconds",
                       "payload_storage", "retained_storage")}}))


if __name__ == "__main__":
    main()
