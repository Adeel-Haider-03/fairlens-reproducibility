"""Audit saved Track L pilot outputs and recompute metrics without reporting outcomes."""
from collections import Counter
import hashlib
import math

import numpy as np

from research.artifacts import canonical_hash
from research.evaluation import evaluate_predictions
from scripts.legacy_balancing import make_d18_plan
from scripts.legacy_partition_accounting import _row_digest
from scripts.legacy_rung_protocol import ceo_candidate_identity


PARTITIONS = ("train", "validation", "test")
CANDIDATES = ("ceo_fnr", "ceo_fpr", "ceo_weighted")  # historical tie order
PREDICTORS = ("baseline", "reweighing", "adb", "d18_baseline")
HISTORICAL = ("baseline", "reweighing", "adb", *CANDIDATES, "historical_guard")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _counts(values):
    return {str(i): int(np.sum(np.asarray(values) == i)) for i in (0, 1)}


def _array_hash(value):
    a = np.ascontiguousarray(value)
    return canonical_hash({"dtype": a.dtype.str, "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()})


def _check_lineage(meta, arrays):
    stages = meta["stages"]
    for name, stage in stages.items():
        identity = stage["identity"]
        _require(canonical_hash(identity) == stage["run_id"], f"{name} run identity checksum differs")
        if name in CANDIDATES:
            continue
        _require(all(identity[k] == meta[k] for k in ("dataset", "legacy_seed", "family", "implementation_id"))
                 and identity["preparation_id"] == canonical_hash(meta["preparation"]) and identity["method"] == name,
                 f"{name} identity differs from the prepared task")
    model_seed = 42 if meta["family"] == "TabNet" else meta["legacy_seed"]
    base = stages.get("baseline", stages.get("d18_baseline"))["identity"]
    _require(base["training_seed"] == meta["model_seed"] == model_seed, "Different historical model seed")
    if meta["branch"] == "d18":
        original = {k: v for k, v in base.items() if k not in ("training_order_sha256", "sampler_seed")}
        _require(base["sampler_seed"] == 6000 and
                 base["training_order_sha256"] == _row_digest(arrays["d18_fit_ordinals"]) and
                 meta["comparator_baseline_id"] == canonical_hash({**original, "method": "baseline"}),
                 "D18 comparator or training order identity differs")
        return
    weights = _array_hash(arrays["reweighing_weights"]) if "reweighing_weights" in arrays else None
    for name in ("reweighing", "adb"):
        _require(stages[name]["identity"]["weight_sha256"] == weights and
                 (weights is None) == (stages[name]["status"] == "blocked"), "Historical weight lineage differs")
    adb = stages["adb"]
    parent = canonical_hash({"run_id": adb["run_id"], "output_sha256": adb.get("output_sha256")})
    _require(adb["parent_artifact_id"] == parent, "ADB parent artifact identity differs")
    sources = {"fallback": stages["reweighing"]["run_id"]}
    for name in CANDIDATES:
        constraint = name.removeprefix("ceo_")
        options = ceo_candidate_identity(parent_id=parent, partition_id=meta["preparation"]["partition_id"],
                                         implementation_id=meta["implementation_id"], cost_constraint=constraint,
                                         prediction_seed=meta["legacy_seed"])
        _require(stages[name]["run_id"] == options["candidate_id"], f"{name} candidate identity differs")
        sources[constraint] = stages[name]["run_id"]
    if stages["historical_guard"]["status"] == "blocked":
        sources = {name: stages[name]["run_id"] for name in HISTORICAL if name != "historical_guard"}
    _require(stages["historical_guard"]["identity"]["source_run_ids"] == sources,
             "Historical guard source identities differ")


def _check_partitions(arrays, account, source_vectors, preparation):
    sizes = account["partition_rows"]
    n = sum(sizes.values())
    if source_vectors is not None:
        _require(len(source_vectors) == 2 and all(np.shape(v) == (n,) for v in source_vectors),
                 "Archived source vectors differ from the partition population")
    rows = []
    for part in PARTITIONS:
        ids = np.asarray(arrays[f"{part}_ordinals"])
        _require(ids.shape == (sizes[part],) and ids.dtype.kind in "iu" and
                 np.all((ids >= 0) & (ids < n)) and len(np.unique(ids)) == len(ids),
                 f"Invalid or duplicate {part} ordinals")
        _require(_row_digest(ids) == account["partition_ordinals_sha256"][part],
                 f"{part} ordinal order differs from archived accounting")
        for idx, key in enumerate(("y", "a")):
            v = np.asarray(arrays[f"{part}_{key}"])
            _require(v.shape == ids.shape and v.dtype.kind in "biuf" and np.isin(v, [0, 1]).all(),
                     f"{part}_{key} must be aligned and binary")
            if source_vectors is not None:
                _require(np.array_equal(v, np.asarray(source_vectors[idx])[ids]),
                         f"{part}_{key} values differ from archived source rows")
        rows.append(ids)
    _require(len(np.unique(np.concatenate(rows))) == n, "Historical train/validation/test partitions overlap")
    _require(_counts(arrays["train_y"]) == account["train_label_counts"] and
             _counts(arrays["validation_a"]) == account["validation_group_counts"],
             "Training class or validation group counts differ from archived accounting")
    vectors = {part: {f"{field}_sha256": _row_digest(arrays[f"{part}_{field}"])
                      for field in ("y", "a")} for part in PARTITIONS}
    partition_id = canonical_hash({"schema_version": 1, "raw_sha256": preparation["data_sha256"],
                                   "partition_ordinals_sha256": account["partition_ordinals_sha256"],
                                   "ordered_labels_and_groups": vectors})
    _require(preparation["partition_id"] == partition_id and preparation["partition_rows"] == sizes and
             preparation["partition_ordinals_sha256"] == account["partition_ordinals_sha256"],
             "Prepared partition identity differs from the ordered input arrays")


def _verify_guard(stages, metrics, arrays):
    # Reconstruct the tag's selection from validation rows, with strict
    # improvement of four-place rounded |SPD| and the original tie order.
    guard = stages["historical_guard"]
    unavailable = [s for s in ("baseline", "reweighing", "adb") if stages[s]["status"] != "success"]
    if unavailable:
        _require(guard["status"] == "blocked" and guard["unavailable_stages"] == unavailable
                 and guard["selected_stage"] is None and guard["selected_run_id"] is None
                 and guard["triggers"] == ["upstream_predictor_unavailable"],
                 "Historical guard must be blocked following a predictor failure")
        return
    _require(guard["status"] != "blocked", "Completed historical predictors cannot block the guard")
    fallback = "reweighing"
    selected = fallback
    any_validation = any(name in metrics for name in (*CANDIDATES, fallback))
    support = min(_counts(arrays["validation_a"]).values())
    triggers = ["support_undefined"] if not any_validation else ["support"]
    if any_validation and support >= 50:
        best_spd = math.inf
        triggers = ["no_qualified_candidate"]
        for name in CANDIDATES:
            if name not in metrics:
                continue
            val = metrics[name]["validation"]
            overall = val["overall"]
            accuracy = overall["metrics"]["accuracy"]["value"]
            ba = overall["metrics"]["balanced_accuracy"]["value"]
            if ba is None:  # The tag averages recall over observed true classes.
                ba = accuracy
            spd = val["fairness"]["spd"]["value"]
            if (accuracy >= val["diagnostics"]["majority_class_accuracy"] - 1e-9 and ba >= .55
                    and .02 <= overall["rates"]["selection_rate"]["value"] <= .98 and spd is not None):
                rounded = abs(round(spd, 4))
                if rounded < best_spd:
                    selected, best_spd, triggers = name, rounded, []
    if "selected_stage" in guard or guard["status"] == "success":
        _require(guard.get("selected_stage") == selected and
                 guard.get("selected_run_id") == stages[selected]["run_id"] and guard.get("triggers") == triggers,
                 "Historical guard selection differs from validation-only replay")
        _require((guard["status"] == "success") == (stages[selected]["status"] == "success"),
                 "Historical guard status differs from its selected stage")
    else:
        _require(stages[selected]["status"] != "success", "Historical guard omitted a usable selected stage")


def audit_outputs(metadata, arrays, accounting_partition, expected_branch, *, source_vectors=None):
    """Return (private full-precision metrics, masked status/resource summary).

    When supplied, source_vectors are (y, A) in original archived CSV order,
    independently read and authenticated by the caller. Historical metrics use
    the archive's positive-label coding, including its adverse-event targets.
    """
    account = accounting_partition
    _require(expected_branch in ("historical", "d18") and metadata["branch"] == expected_branch,
             "Unexpected historical pilot branch")
    _require(metadata["legacy_seed"] == account["legacy_seed"], "Different accounting partition seed")
    stages = metadata["stages"]
    names = HISTORICAL if expected_branch == "historical" else ("d18_baseline",)
    _require(set(stages) == set(names), "Incomplete or unexpected stage inventory")
    _require(all(isinstance(stages[s]["run_id"], str) and stages[s]["run_id"] for s in names) and
             len({stages[s]["run_id"] for s in names}) == len(names), "Duplicate or missing stage identities")
    keys = {f"{part}_{field}" for part in PARTITIONS for field in ("ordinals", "y", "a")}
    _require(keys <= set(arrays), "Missing historical partition arrays")
    _check_partitions(arrays, account, source_vectors, metadata["preparation"])
    if expected_branch == "d18":
        _require(metadata["dataset"] == "adult" and "d18" in account, "D18 requires the archived Adult partition")
        sampling = make_d18_plan(arrays["train_ordinals"], arrays["train_y"]).metadata
        _require(metadata.get("d18_sampling") == sampling and all(sampling[k] == v for k, v in account["d18"].items()),
                 "D18 sampling differs from training-only replay or archived accounting")
        keys.add("d18_fit_ordinals")
        _require("d18_fit_ordinals" in arrays and np.asarray(arrays["d18_fit_ordinals"]).dtype.kind in "iu" and
                 np.array_equal(arrays["d18_fit_ordinals"], sampling["shuffled_training_ordinals"]),
                 "D18 fit ordinals differ from the recorded training shuffle")
    else:
        _require(metadata.get("d18_sampling") is None, "Unexpected D18 sampling on historical branch")
        if "reweighing_weights" in arrays:
            keys.add("reweighing_weights")
            w = np.asarray(arrays["reweighing_weights"])
            _require(w.shape == np.shape(arrays["train_y"]) and w.dtype.kind in "iuf" and
                     np.isfinite(w).all() and np.all(w >= 0), "Reweighing weights differ from training rows")
    metrics = {}
    statuses, timings, attempts = {}, {}, {}
    for name in names:
        stage = stages[name]
        status, elapsed, fits = stage["status"], stage["elapsed_seconds"], stage["predictor_fit_attempts"]
        _require(status in {"success", "failed", "blocked"}, f"Invalid {name} status")
        _require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0, f"Invalid {name} timing")
        _require(type(fits) is int and fits in (0, 1), f"Invalid {name} predictor fit attempts")
        if status == "blocked" or name not in PREDICTORS:
            _require(fits == 0, f"{name} cannot have a predictor fit attempt")
        elif status == "success":
            _require(fits == 1, f"Missing predictor fit attempt for successful {name}")
        statuses[name], timings[name], attempts[name] = status, elapsed, fits
        if status != "success" or name == "historical_guard":
            _require("output_sha256" not in stage, f"Unexpected prediction checksums on {name}")
            if status == "failed" and name != "historical_guard":
                _require(bool(stage.get("error", {}).get("type")), f"Missing retained failure for {name}")
            if status == "blocked":
                _require(bool(stage.get("reason")), f"Missing blocked-stage reason for {name}")
            continue
        metrics[name] = {}
        digests = {}
        for part in ("validation", "test"):
            label_key, score_key = f"{name}_{part}_labels", f"{name}_{part}_scores"
            keys.update((label_key, score_key))
            _require(label_key in arrays and score_key in arrays, f"Missing saved {name} outputs on {part}")
            digests.update({k: _array_hash(arrays[k]) for k in (label_key, score_key)})
            metrics[name][part] = evaluate_predictions(arrays[f"{part}_y"], arrays[label_key],
                                                       arrays[f"{part}_a"], arrays[score_key],
                                                       score_semantics="outcome_probability")
        _require(stage["output_sha256"] == digests, f"{name} prediction checksums differ")
    if expected_branch == "historical":
        _require(all((statuses[name] == "blocked") == (statuses["adb"] != "success") for name in CANDIDATES),
                 "Raw CEO candidate availability differs from its ADB parent")
        _verify_guard(stages, metrics, arrays)
    _require(set(arrays) == keys, "Unexpected output arrays for declared stages")
    _check_lineage(metadata, arrays)
    total_fits = sum(attempts.values())
    _require(type(metadata["predictor_fit_attempts"]) is int and metadata["predictor_fit_attempts"] == total_fits,
             "Total predictor fit attempts differ from stage records")
    audit = {"stages": len(names), "stage_statuses": statuses, "status_counts": dict(Counter(statuses.values())),
             "elapsed_seconds_by_stage": timings, "predictor_fit_attempts": total_fits,
             "partition_rows": dict(account["partition_rows"]), "source_vectors_checked": source_vectors is not None}
    if expected_branch == "d18":
        audit["d18_fit_rows"] = sampling["balanced_training_rows"]
    else:
        weight_seconds = stages["reweighing"]["weight_transform_seconds"]
        _require(type(weight_seconds) in (int, float) and math.isfinite(weight_seconds) and weight_seconds >= 0,
                 "Invalid historical weight transform timing")
        audit["weight_transform_seconds"] = weight_seconds
    return metrics, audit
