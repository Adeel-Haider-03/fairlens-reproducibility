"""Replay the saved final-rung Adult TabNet pilot, including sampling weights and memory observations."""
from datetime import datetime
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from scripts import verify_onehot_pilot as measured
from scripts.check_favorable_labels import require
from scripts.legacy_onehot_pipeline import verify_onehot_outputs
from scripts.run_measured_pilot import read
from scripts.summarize_measured_pilot import _resource_checks


def timing_audit(meta, scientific_audit):
    """Report realized family predictors and the role of the weights from authenticated raw stage outputs."""
    require(meta["family"] == "TabNet", "Expected the TabNet family")
    audit = measured.timing_audit(meta, scientific_audit)
    methods = {}
    for name, nominal in (("baseline", "TabNet"), ("reweighing", "RW-TabNet")):
        stage = meta["stages"][name]
        row = meta["truthful_outputs"][name]
        require(row["requested_family"] == "TabNet" and row["training_seed"] == meta["seed_roles"]["training_seed"]
                and row["status"] == stage["status"] and row["predictor_fit_attempts"] == stage["predictor_fit_attempts"],
                f"{name} family, seed or fit accounting differs")
        method = None
        if stage["status"] == "success":
            method = nominal
            if "majority_fallback" in stage:
                require(stage["majority_fallback"] == {"reason": "single training class"} and stage["predictor_fit_attempts"] == 0,
                        "A successful TabNet fallback must be the recorded single-class majority")
                method = "training_majority"
        require(row["realized_method"] == method, f"Incorrect realized {name} method")
        methods[name] = method
    rw = meta["stages"]["reweighing"]
    weight_id = rw["identity"]["weight_sha256"]
    require((weight_id is None) == (rw["status"] == "blocked") and
            meta["truthful_outputs"]["reweighing"]["requested_training_weights"] ==
            {"sha256": weight_id, "role": "weighted_sampling"}, "TabNet reweighing must bind its sampler weights")
    return {**audit, "family_methods": methods, "reweighing_weight_role": "weighted_sampling"}


def _check_measurement(report, audit, meta):
    from scripts.pilot_tree_memory import validate_tree_summary

    adapter = measured._seconds(report["adapter_elapsed_seconds"], "adapter", positive=True)
    workload = measured._seconds(report["measured_workload_seconds"], "workload", positive=True)
    resources = report["resources"]
    _resource_checks(resources, workload)
    total_stages = sum(audit["elapsed_seconds_by_stage"].values()) + audit["weight_transform_seconds"]
    require(total_stages <= adapter <= resources["elapsed_seconds"], "Inconsistent TabNet pilot timers")
    start, end = (datetime.fromisoformat(report[name]) for name in ("started_at", "finished_at"))
    require(start.utcoffset() is not None and end.utcoffset() is not None and end >= start, "Invalid pilot timestamps")
    runtime = report["torch_runtime"]
    require(set(runtime) == {"intraop_threads", "interop_threads", "cuda_available"} and
            type(runtime["intraop_threads"]) is int and runtime["intraop_threads"] == report["binding"]["threads"] == 6
            and type(runtime["interop_threads"]) is int and runtime["interop_threads"] > 0 and runtime["cuda_available"] is False,
            "Torch runtime differs from the six-thread CPU reference")
    child = measured.adb_child_resources(meta)
    worker_pid = resources["baseline"]["pid"]
    require(report["adb_child_resources"] == child and child["pid"] != worker_pid, "ADB child observation differs")
    tree = report["adapter_tree_memory"]
    validate_tree_summary(tree, worker_pid, child["pid"])
    for peak, snapshot in ((tree["worker_tree_peak"], resources["baseline"]),
                           (tree["adb_tree_peak"], child["last_live_sample"])):
        if peak is not None and snapshot is not None:
            require(peak["processes"][0]["creation_filetime_100ns"] == snapshot["creation_filetime_100ns"],
                    "Process-tree witness differs from the sampled process creation identity")
    require(report["audit"] == audit and report["outcome"] == measured.outcome(audit),
            "TabNet pilot masked accounting differs on replay")


def verify(output, archive):
    """Read all persisted arrays with pickle disabled, replay private diagnostics, and return the masked measurement."""
    from scripts.legacy_tabnet_pilot_inputs import inputs, prepare

    output = Path(output)
    require(output.is_dir() and not output.is_symlink() and (output / "measurement.json").is_file(),
            "No completed TabNet timing measurement in this attempt")
    require({p.name for p in output.iterdir()} == {"measurement.json", "request.json", "payload"},
            "Unexpected or interrupted TabNet attempt inventory")
    binding = inputs(archive)
    report = read(output / "measurement.json")
    require(report["schema_version"] == 1 and report["kind"] == "representative_tabnet_onehot_legacy_timing"
            and report["protocol_frozen"] is False and read(output / "request.json") == report["binding"] == binding and
            report["report_id"] == canonical_hash({k: v for k, v in report.items() if k != "report_id"}),
            "Saved pilot identity, request or source binding differs")
    measured._check_files(output, report)
    directory = output / "payload"
    meta = read(directory / "stages.json")
    names = ("dataset", "family", "rung", "legacy_seed")
    require(tuple(meta[k] for k in names) == tuple(binding[k] for k in names) == ("adult", "TabNet", "onehot", 42),
            "Saved stage outputs differ from the fixed Adult TabNet cell")
    prep = meta["preparation"]
    require(canonical_hash(prep) == binding["preparation_id"] and prep["rng_seeds"] == binding["seed_roles"] and
            all(prep[k] == binding[k] for k in ("partition_id", "split_manifest_id")),
            "TabNet preparation differs from the pilot binding")
    previous, data, spec, manifest, prepared = prepare(archive, binding)
    require(prepared.metadata == prep, "Saved TabNet inputs differ from the source reconstruction")
    with np.load(directory / "predictions.npz", allow_pickle=False) as arrays:
        require(len(arrays.files) == len(set(arrays.files)), "Duplicate members in prediction archive")
        # Reconstructs training weights from the observed (group, label) counts,
        # verifies every predictor identity, replays all available raw CEO
        # draws and the validation-only guard, and checks realized methods.
        metrics, scientific = verify_onehot_outputs(meta, arrays, previous, data, spec, manifest)
    require(metrics == read(directory / "metrics.json"), "Private metrics differ from prediction replay")
    _check_measurement(report, timing_audit(meta, scientific), meta)
    return report
