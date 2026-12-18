"""Inspect, time or replay the corrected Adult TabNet task at legacy seed 42."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

# This import sets the same reference CPU policy as the completed RF pilot,
# before numerical libraries are loaded in an independent driver process.
from scripts.run_onehot_pilot import _write_measurement
from research.artifacts import ArtifactStore
from scripts.legacy_tabnet_pilot_inputs import ARCHIVE, inputs, prepare
from scripts.resource_monitor import ResourceMonitor, logical_storage
from scripts.run_measured_pilot import ROOT, read, sha, write_new
from scripts.verify_onehot_pilot import adb_child_resources, outcome


OUTPUT = ROOT / "artifacts/phase2-legacy-adult-tabnet42-onehot"


def torch_runtime():
    import torch
    runtime = {"intraop_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
               "cuda_available": torch.cuda.is_available()}
    if runtime["intraop_threads"] != 6 or runtime["cuda_available"]:
        raise ValueError(f"TabNet requires six intra-op threads on CPU: {runtime}")
    return runtime


def _measure_adapter(directory, prepared, context):
    import numpy as np
    from scripts.legacy_onehot import run_onehot
    from scripts.legacy_onehot_pipeline import verify_onehot_outputs
    from scripts.pilot_tree_memory import ProcessTreeMonitor
    from scripts.verify_tabnet_pilot import timing_audit

    directory.mkdir()
    metadata = None
    # Persist returned failures and all available raw arrays even if stopping
    # the process-tree observer raises or the subsequent scientific audit fails.
    try:
        with ((directory / "run.log").open("x", encoding="utf-8") as log,
              redirect_stdout(log), redirect_stderr(log), ProcessTreeMonitor() as tree):
            start = perf_counter()
            metadata, arrays = run_onehot(prepared, "TabNet")
            seconds = perf_counter() - start
    finally:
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


def run(output, archive):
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
        print("Checking the reference environment and the bound Adult TabNet task", flush=True)
        binding = inputs(archive, live=True)
        write_new(output / "request.json", binding)
        runtime = torch_runtime()
        phase = "preparation"
        previous, data, spec, manifest, prepared = prepare(archive, binding)
        phase = "adapter and artifact audit"
        print("Running the corrected Adult TabNet one-hot task at legacy seed 42", flush=True)
        measured = _measure_adapter(output / "payload", prepared, (previous, data, spec, manifest))
        phase = "measurement"
        resources = monitor.stop()
        if resources["status"] != "passed":
            raise ValueError("Worker resource measurement failed")
        report = {"schema_version": 1, "kind": "representative_tabnet_onehot_legacy_timing", "protocol_frozen": False,
                  "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(), "binding": binding,
                  "torch_runtime": runtime, "resources": resources, **measured, "outcome": outcome(measured["audit"]),
                  "measured_workload_seconds": perf_counter() - start,
                  "timing_scope": "Adapter time measures the one-hot task call. Workload time includes reference checks, PyTorch runtime inspection, preparation, fitting, calibration, persistence, payload checksums, in-worker replay and worker monitor shutdown. Final measurement serialization and fresh replay follow this interval.",
                  "memory_scope": "Worker native peak spans the worker process lifetime through its final snapshot. During the adapter, process-tree samples sum live working sets, which can double-count shared pages and miss peaks between samples. The archived ADB launcher's last live counters are recorded separately.",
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
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="start one fresh Adult TabNet attempt")
    action.add_argument("--verify", action="store_true", help="verify the saved attempt without fitting")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.execute:
        report = run(args.output, args.archive)
    elif args.verify:
        from scripts.verify_tabnet_pilot import verify
        report = verify(args.output, args.archive)
    else:
        binding = inputs(args.archive)
        print(json.dumps({**{k: binding[k] for k in ("node_id", "dataset", "family", "rung", "legacy_seed", "seed_roles")},
                          "output": str(args.output), "output_exists": args.output.exists(), "fits_executed": 0}))
        return
    print(json.dumps({k: report[k] for k in ("report_id", "outcome", "adapter_elapsed_seconds",
                                             "measured_workload_seconds", "payload_storage", "retained_storage")}))


if __name__ == "__main__":
    main()
