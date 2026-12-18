"""Inspect, time, or verify one corrected Adult RF one-hot Track L task at legacy seed 42."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

from research.run import configure_cpu
configure_cpu(6)
os.environ["LOKY_MAX_CPU_COUNT"] = "6"

from research.artifacts import ArtifactStore, canonical_hash
from scripts.legacy_onehot_pilot_inputs import ARCHIVE, inputs, prepare
from scripts.resource_monitor import ResourceMonitor, logical_storage
from scripts.run_measured_pilot import ROOT, read, sha, write_new


OUTPUT = ROOT / "artifacts/phase2-legacy-adult-rf42-onehot"


def _write_measurement(output, measurement):
    """Account for the final JSON file itself before its exclusive write."""
    existing = logical_storage(output)
    total = existing["logical_bytes"]
    while True:
        storage = {"file_count": existing["file_count"] + 1, "logical_bytes": total}
        body = {**measurement, "retained_storage": storage}
        report = {**body, "report_id": canonical_hash(body)}
        # write_new uses this encoding and exactly one LF. The report hash has
        # fixed width. The length stabilizes once the total's digit count does.
        encoded = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        actual = existing["logical_bytes"] + len(encoded)
        if actual == total:
            break
        total = actual
    write_new(output / "measurement.json", report)
    if logical_storage(output) != storage:
        raise ValueError("Retained file count or byte total changed during measurement")
    return report


def _measure_adapter(output, prepared, context):
    import numpy as np
    from scripts.legacy_onehot import run_onehot
    from scripts.legacy_onehot_pipeline import verify_onehot_outputs
    from scripts.verify_onehot_pilot import adb_child_resources, timing_audit

    directory = output / "payload"
    directory.mkdir()
    with (directory / "run.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        start = perf_counter()
        metadata, arrays = run_onehot(prepared, "RF")
        seconds = perf_counter() - start
    # Preserve every returned stage status, including failures, and all
    # available raw arrays before validating their scientific contents.
    write_new(directory / "stages.json", metadata)
    ArtifactStore._arrays(directory / "predictions.npz", arrays)
    del arrays
    with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
        metrics, scientific = verify_onehot_outputs(read(directory / "stages.json"), saved, *context)
    write_new(directory / "metrics.json", metrics)
    return {"adapter_elapsed_seconds": seconds, "payload_storage": logical_storage(directory),
            "checksums": {p.name: sha(p) for p in sorted(directory.iterdir())},
            "audit": timing_audit(metadata, scientific), "adb_child_resources": adb_child_resources(metadata)}


def run(output, archive):
    from joblib import effective_n_jobs
    from scripts.verify_onehot_pilot import outcome

    output, archive = Path(output), Path(archive)
    # Exclusive creation reserves the attempt before preflight or fitting.
    # Concurrent callers cannot write a second fit into the same directory.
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
        print("Checking the reference environment and bound Adult RF task", flush=True)
        binding = inputs(archive, live=True)
        write_new(output / "request.json", binding)
        jobs = effective_n_jobs(-1)
        if not 1 <= jobs <= 6:
            raise ValueError("The tagged forest would exceed the six-thread reference limit")
        phase = "preparation"
        previous, data, spec, manifest, prepared = prepare(archive, binding)
        phase = "adapter and artifact audit"
        print("Running the corrected Adult RF one-hot task at legacy seed 42", flush=True)
        measured = _measure_adapter(output, prepared, (previous, data, spec, manifest))
        phase = "measurement"
        resources = monitor.stop()
        if resources["status"] != "passed":
            raise ValueError("Resource monitoring failed")
        report = {"schema_version": 1, "kind": "representative_onehot_legacy_timing",
                  "protocol_frozen": False, "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
                  "binding": binding, "effective_rf_jobs": jobs, "resources": resources, **measured,
                  "measured_workload_seconds": perf_counter() - start, "outcome": outcome(measured["audit"]),
                  "timing_scope": "Adapter time covers the one-hot task call. Workload time covers live reference checks, preparation, adapter, payload writes, checksums and the in-worker scientific audit, through monitor shutdown. Final measurement serialization and independent replay are outside this interval.",
                  "storage_scope": "Payload counts stages.json, predictions.npz, metrics.json and run.log. Retained storage also counts request.json and measurement.json, using logical file sizes.",
                  "memory_scope": "Worker native peak is the process-lifetime working-set peak through its final snapshot. The archived ADB child has a separate last-live snapshot, when available. Its lifetime peak is observed through that poll."}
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
    action.add_argument("--execute", action="store_true", help="start a single fresh timing attempt")
    action.add_argument("--verify", action="store_true", help="replay an existing attempt without fitting")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if not args.execute and not args.verify:
        binding = inputs(args.archive)
        print(json.dumps({"node_id": binding["node_id"], "dataset": binding["dataset"], "family": binding["family"],
                          "rung": binding["rung"], "legacy_seed": binding["legacy_seed"], "seed_roles": binding["seed_roles"],
                          "output": str(args.output), "output_exists": args.output.exists(), "fits_executed": 0}))
        return
    if args.execute:
        report = run(args.output, args.archive)
    else:
        from scripts.verify_onehot_pilot import verify
        report = verify(args.output, args.archive)
    print(json.dumps({k: report[k] for k in ("report_id", "outcome", "adapter_elapsed_seconds",
                                             "measured_workload_seconds", "payload_storage", "retained_storage")}))


if __name__ == "__main__":
    main()
