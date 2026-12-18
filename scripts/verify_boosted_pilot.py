"""Fit-free replay of a saved, single-family Adult XGBoost or LightGBM timing pilot."""
from datetime import datetime
from pathlib import Path

import numpy as np

from research.artifacts import canonical_hash
from scripts import verify_onehot_pilot as measured
from scripts.check_favorable_labels import require
from scripts.legacy_onehot_pipeline import verify_onehot_outputs
from scripts.pilot_tree_memory import validate_tree_summary
from scripts.run_measured_pilot import read
from scripts.summarize_measured_pilot import _resource_checks


FAMILIES = ("XGBoost", "LightGBM")


def timing_audit(meta, scientific_audit):
    """Summarize the actual baseline/reweighted estimator and keep private predictions and guard choices masked."""
    family = meta["family"]
    require(family in FAMILIES, "Expected a boosted-tree pilot family")
    audit = measured.timing_audit(meta, scientific_audit)
    methods = {}
    for name, nominal in (("baseline", family), ("reweighing", f"RW-{family}")):
        stage, row = meta["stages"][name], meta["truthful_outputs"][name]
        attempts = stage["predictor_fit_attempts"]
        require(row["requested_family"] == family and row["training_seed"] == meta["seed_roles"]["training_seed"] and
                row["status"] == stage["status"] and row["predictor_fit_attempts"] == attempts,
                f"{name} family, seed or fit accounting differs")
        method = None
        if stage["status"] == "success":
            fallback = stage.get("majority_fallback")
            method = nominal
            if fallback is not None:
                single = attempts == 0 and fallback == {"reason": "single training class"}
                fit_error = attempts == 1 and fallback.get("exception") == "ValueError" and isinstance(fallback.get("reason"), str)
                require(single or fit_error, f"Unsupported {name} majority fallback")
                method = "training_majority"
            expected_fallback = None if fallback is None else {"requested_method": nominal, **fallback}
            require(row["majority_fallback"] == expected_fallback, f"Incorrect {name} fallback provenance")
        require(row["realized_method"] == method, f"Incorrect realized {name} tree method")
        methods[name] = method
    reweighted = meta["stages"]["reweighing"]
    weight_id = reweighted["identity"]["weight_sha256"]
    require((weight_id is None) == (reweighted["status"] == "blocked") and
            meta["truthful_outputs"]["reweighing"]["requested_training_weights"] ==
            {"sha256": weight_id, "role": "sample_weight"}, "Boosted reweighing must bind estimator sample weights")
    return {**audit, "family_methods": methods, "reweighing_weight_role": "sample_weight"}


def _check_resources(report, audit, meta):
    from scripts.run_boosted_pilot import validate_runtime

    validate_runtime(report["boosted_runtime"], report["binding"])
    adapter = measured._seconds(report["adapter_elapsed_seconds"], "adapter", positive=True)
    workload = measured._seconds(report["measured_workload_seconds"], "workload", positive=True)
    resources = report["resources"]
    _resource_checks(resources, workload)
    serial = sum(audit["elapsed_seconds_by_stage"].values()) + audit["weight_transform_seconds"]
    require(serial <= adapter <= resources["elapsed_seconds"], "Inconsistent boosted-tree pilot times")
    started, finished = (datetime.fromisoformat(report[k]) for k in ("started_at", "finished_at"))
    require(started.utcoffset() is not None and finished.utcoffset() is not None and finished >= started,
            "Invalid boosted-tree pilot timestamps")
    child = measured.adb_child_resources(meta)
    worker = resources["baseline"]
    require(child == report["adb_child_resources"] and child["pid"] != worker["pid"], "ADB child observation differs")
    tree = report["adapter_tree_memory"]
    validate_tree_summary(tree, worker["pid"], child["pid"])
    for peak, snapshot in ((tree["worker_tree_peak"], worker), (tree["adb_tree_peak"], child["last_live_sample"])):
        if peak is not None and snapshot is not None:
            require(peak["processes"][0]["creation_filetime_100ns"] == snapshot["creation_filetime_100ns"],
                    "Tree witness and native snapshot have different process creation identities")
    require(report["audit"] == audit and report["outcome"] == measured.outcome(audit),
            "Saved boosted-tree stage accounting differs from replay")


def verify(output, archive, family):
    """Bind the selected family before reading its raw output, then recompute its private metrics and masked report."""
    from scripts.legacy_boosted_pilot_inputs import inputs, prepare

    require(family in FAMILIES, "Select XGBoost or LightGBM")
    output = Path(output)
    require(output.is_dir() and not output.is_symlink() and (output / "measurement.json").is_file(),
            "No completed boosted-tree timing attempt")
    require({p.name for p in output.iterdir()} == {"request.json", "measurement.json", "payload"},
            "Unexpected or interrupted attempt inventory")
    binding = inputs(archive, family)
    report = read(output / "measurement.json")
    require(report["schema_version"] == 1 and report["kind"] == "representative_boosted_onehot_legacy_timing" and
            report["protocol_frozen"] is False and read(output / "request.json") == report["binding"] == binding and
            report["report_id"] == canonical_hash({k: v for k, v in report.items() if k != "report_id"}),
            "Saved pilot identity, requested family or source binding differs")
    measured._check_files(output, report)
    directory = output / "payload"
    meta = read(directory / "stages.json")
    names = ("dataset", "family", "rung", "legacy_seed")
    require(tuple(meta[k] for k in names) == tuple(binding[k] for k in names) == ("adult", family, "onehot", 42),
            "Saved raw stages do not belong to the requested Adult family")
    prep = meta["preparation"]
    require(canonical_hash(prep) == binding["preparation_id"] and prep["rng_seeds"] == binding["seed_roles"] and
            all(prep[k] == binding[k] for k in ("partition_id", "split_manifest_id")),
            "Boosted-tree inputs differ from the bound preparation")
    previous, data, spec, manifest, prepared = prepare(archive, binding)
    require(prepared.metadata == prep, "Saved one-hot inputs differ from the source reconstruction")
    with np.load(directory / "predictions.npz", allow_pickle=False) as arrays:
        require(len(arrays.files) == len(set(arrays.files)), "Duplicate members in prediction archive")
        # Independently recomputes each training weight, all available raw CEO
        # outputs and the validation-selected guard, including failure/fallback cases.
        metrics, science = verify_onehot_outputs(meta, arrays, previous, data, spec, manifest)
    require(read(directory / "metrics.json") == metrics, "Private metrics differ from boosted prediction replay")
    _check_resources(report, timing_audit(meta, science), meta)
    return report
