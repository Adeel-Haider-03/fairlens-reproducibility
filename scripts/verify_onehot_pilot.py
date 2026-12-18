"""Replay the saved, bounded Adult RF one-hot timing attempt without running a predictor."""
from collections import Counter
from datetime import datetime
import math
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from scripts.check_favorable_labels import require
from scripts.legacy_onehot_pipeline import verify_onehot_outputs
from scripts.legacy_pilot_audit import HISTORICAL
from scripts.resource_monitor import logical_storage
from scripts.run_measured_pilot import read, sha
from scripts.summarize_measured_pilot import _resource_checks


PAYLOAD = {"run.log", "stages.json", "predictions.npz", "metrics.json"}
PREDICTORS = ("baseline", "reweighing", "adb")


def _seconds(value, label, *, positive=False):
    require(type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0),
            f"Invalid {label} seconds")
    return value


def timing_audit(meta, scientific_audit):
    """Add measured per-operation timings to the verifier's masked scientific summary."""
    stages = meta["stages"]
    require(set(stages) == set(HISTORICAL), "Unexpected stage inventory for the one-hot pilot")
    statuses, elapsed, attempts = {}, {}, {}
    for name in HISTORICAL:
        stage = stages[name]
        status, fits = stage["status"], stage["predictor_fit_attempts"]
        require(status in ("success", "failed", "blocked") and type(fits) is int and fits in (0, 1) and
                (fits == 0 or (name in PREDICTORS and status != "blocked")), f"Invalid {name} status or predictor count")
        if status == "success" and name in PREDICTORS and "majority_fallback" not in stage:
            require(fits == 1, f"Missing predictor attempt at {name}")
        statuses[name], attempts[name] = status, fits
        elapsed[name] = _seconds(stage["elapsed_seconds"], name)
    total = sum(attempts.values())
    require(meta["predictor_fit_attempts"] == scientific_audit["predictor_fit_attempts"] == total and
            scientific_audit["status_counts"] == dict(Counter(statuses.values())) and
            scientific_audit["raw_prediction_stages"] == sum(statuses[n] == "success" for n in HISTORICAL if n != "historical_guard"),
            "Scientific stage accounting differs from the realized operations")
    weight_time = _seconds(stages["reweighing"]["weight_transform_seconds"], "weight transform")
    return {**scientific_audit, "stage_statuses": statuses, "elapsed_seconds_by_stage": elapsed,
            "predictor_fit_attempts_by_stage": attempts, "weight_transform_seconds": weight_time,
            "majority_fallbacks": [name for name in ("baseline", "reweighing") if "majority_fallback" in stages[name]],
            "partition_rows": meta["preparation"]["partition_rows"]}


def outcome(audit):
    complete = (audit["predictor_fit_attempts"] == 3 and audit["status_counts"] == {"success": len(HISTORICAL)}
                and not audit["majority_fallbacks"])
    return {"status": "complete" if complete else "partial", "predictor_fit_attempts": audit["predictor_fit_attempts"],
            "stage_status_counts": audit["status_counts"]}


def adb_child_resources(meta):
    """Report the child's native counters through its last live poll, including any missed observation."""
    stage = meta["stages"]["adb"]
    pid = stage.get("adb_child_pid")
    sample = stage.get("adb_child_last_live_sample")
    error = stage.get("adb_child_sampling_error")
    if pid is None:
        require(sample is None and error is None and stage["status"] != "success", "Missing launched ADB child identity")
        status = "no_pid_observed"
    else:
        require(type(pid) is int and pid > 0 and stage["predictor_fit_attempts"] == 1, "Invalid ADB child PID")
        require(error is None or isinstance(error, str), "Invalid ADB sampling error")
        status = "no_sample" if sample is None else "sampled"
        if sample is not None:
            require(sample["pid"] == pid and isinstance(sample["creation_filetime_100ns"], str) and
                    sample["creation_filetime_100ns"].isdigit(), "ADB child sample identity differs")
            for current, peak in (("resident_bytes", "native_lifetime_peak_resident_bytes"),
                                  ("private_commit_bytes", "native_lifetime_peak_private_commit_bytes")):
                require(type(sample[current]) is int and type(sample[peak]) is int and 0 <= sample[current] <= sample[peak]
                        and sample[peak] > 0, "Invalid ADB child memory counters")
            _seconds(sample["cpu_seconds"], "child CPU")
    return {"status": status, "pid": pid, "last_live_sample": sample, "sampling_error": error}


def _check_files(output, report):
    directory = output / "payload"
    require(set(report["checksums"]) == PAYLOAD and {p.name for p in directory.iterdir()} == PAYLOAD and
            all((directory / name).is_file() and sha(directory / name) == report["checksums"][name] for name in PAYLOAD),
            "Payload files or checksums differ from the completed attempt")
    require(logical_storage(directory) == report["payload_storage"] and report["payload_storage"]["file_count"] == 4,
            "Payload bytes or file count differ")
    require(logical_storage(output) == report["retained_storage"] and report["retained_storage"]["file_count"] == 6,
            "Total retained bytes or file count differ")


def _check_measurement(report, audit, stages):
    adapter = _seconds(report["adapter_elapsed_seconds"], "adapter", positive=True)
    workload = _seconds(report["measured_workload_seconds"], "workload", positive=True)
    resources = report["resources"]
    _resource_checks(resources, workload)
    total_stages = sum(audit["elapsed_seconds_by_stage"].values()) + audit["weight_transform_seconds"]
    require(total_stages <= adapter <= resources["elapsed_seconds"], "Serial stage, adapter or worker timing is inconsistent")
    start, end = (datetime.fromisoformat(report[name]) for name in ("started_at", "finished_at"))
    require(start.utcoffset() is not None and end.utcoffset() is not None and end >= start, "Invalid pilot timestamps")
    require(type(report["effective_rf_jobs"]) is int and 1 <= report["effective_rf_jobs"] <= report["binding"]["threads"] == 6,
            "RF worker count differs from its reference budget")
    require(report["adb_child_resources"] == adb_child_resources(stages), "ADB child resource evidence differs")
    if report["adb_child_resources"]["pid"] is not None:
        require(report["adb_child_resources"]["pid"] != resources["baseline"]["pid"], "ADB child and worker identity coincide")
    require(report["audit"] == audit and report["outcome"] == outcome(audit), "Masked audit or outcome differs on replay")


def verify(output, archive):
    """Authenticate the attempt, recompute its metrics and selected source privately, and return its masked report."""
    from scripts.legacy_onehot_pilot_inputs import inputs, prepare

    output = Path(output)
    require(output.is_dir() and not output.is_symlink() and (output / "measurement.json").is_file(),
            "No completed one-hot pilot measurement in this attempt")
    require({path.name for path in output.iterdir()} == {"measurement.json", "request.json", "payload"},
            "Unexpected or interrupted attempt inventory")
    binding = inputs(archive)
    report = read(output / "measurement.json")
    require(report["schema_version"] == 1 and report["kind"] == "representative_onehot_legacy_timing" and
            report["protocol_frozen"] is False and read(output / "request.json") == report["binding"] == binding and
            report["report_id"] == canonical_hash({k: v for k, v in report.items() if k != "report_id"}),
            "Pilot identity, request or source binding differs")
    _check_files(output, report)
    directory = output / "payload"
    meta = read(directory / "stages.json")
    require((meta["dataset"], meta["family"], meta["rung"], meta["legacy_seed"]) ==
            (binding["dataset"], binding["family"], binding["rung"], binding["legacy_seed"]) == ("adult", "RF", "onehot", 42),
            "Saved outputs do not belong to the fixed Adult RF one-hot task")
    require(canonical_hash(meta["preparation"]) == binding["preparation_id"] and
            all(meta["preparation"][k] == binding[k] for k in ("partition_id", "split_manifest_id")) and
            meta["preparation"]["rng_seeds"] == binding["seed_roles"], "Saved scientific preparation differs from the pilot binding")
    previous, data, spec, manifest, prepared = prepare(archive, binding)
    require(meta["preparation"] == prepared.metadata, "Saved one-hot inputs differ from bound reconstruction")
    with np.load(directory / "predictions.npz", allow_pickle=False) as arrays:
        require(len(arrays.files) == len(set(arrays.files)), "Duplicate members in the prediction archive")
        metrics, scientific_audit = verify_onehot_outputs(meta, arrays, previous, data, spec, manifest)
    require(metrics == read(directory / "metrics.json"), "Private metrics differ from prediction replay")
    _check_measurement(report, timing_audit(meta, scientific_audit), meta)
    return report
