"""Replay a bound Track L task's outputs and decisions without fitting any estimator."""
import math

import numpy as np

from research.artifacts import canonical_hash
from research.methods.postprocessing import _finite_or_description
from scripts import (legacy_german_group_audit, legacy_joint_split_pipeline, legacy_onehot_pipeline,
                     legacy_rng_audit, legacy_truthful_outputs)
from scripts.legacy_accounting import require
from scripts.legacy_german_group_audit import _replay_candidate
from scripts.legacy_partition_accounting import _row_digest
from scripts.legacy_pilot_audit import CANDIDATES, HISTORICAL, PARTITIONS, PREDICTORS
from scripts.legacy_rng_audit import _weights
from scripts.legacy_rung_protocol import ceo_candidate_identity
from scripts.legacy_separated_rng import _run_guard
from scripts.legacy_truthful_outputs import _family_method, _predictions


# These rungs additionally publish the realized method and per-array references.
DESCRIPTIONS = {
    legacy_truthful_outputs.RUNG: legacy_truthful_outputs.describe_outputs,
    legacy_rng_audit.RUNG: legacy_rng_audit.describe_rng_outputs,
    legacy_german_group_audit.RUNG: legacy_german_group_audit.describe_german_outputs,
    legacy_joint_split_pipeline.RUNG: legacy_joint_split_pipeline.describe_joint_outputs,
    legacy_onehot_pipeline.RUNG: legacy_onehot_pipeline.describe_onehot_outputs,
}


def _seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _check_stage(name, stage, family, arrays):
    """Check terminal evidence and return the exact set of arrays owned by this stage."""
    status, fits = stage["status"], stage["predictor_fit_attempts"]
    require(status in ("success", "failed", "blocked") and _seconds(stage["elapsed_seconds"]),
            f"Invalid status or timing for {name}")
    require(type(fits) is int and fits in (0, 1) and (not fits or (name in PREDICTORS and status != "blocked")),
            f"Invalid predictor attempts for {name}")
    require(("error" in stage) == (status == "failed") and ("reason" in stage) == (status == "blocked"),
            f"Inconsistent failure evidence for {name}")
    if status == "failed":
        error = stage["error"]
        require(isinstance(error, dict) and isinstance(error.get("type"), str) and error["type"]
                and isinstance(error.get("message"), str), f"Missing failure details for {name}")
    if status == "blocked":
        require(name not in ("baseline", "d18_baseline"), f"{name} has no upstream dependency")
        require(isinstance(stage["reason"], str) and stage["reason"], f"Missing blocking reason for {name}")
        if name in CANDIDATES:
            require(stage["reason"] == "ADB parent unavailable", f"Incorrect blocking reason for {name}")
    if "ceo_parameters" in stage:
        require(name in CANDIDATES and status != "blocked", f"Unexpected calibration for {name}")
    if "majority_fallback" in stage:
        require(name in ("baseline", "reweighing", "d18_baseline") and status == "success"
                and isinstance(stage["majority_fallback"], dict), f"Unexpected fallback on {name}")
    if status != "success" or name == "historical_guard":
        require("output_sha256" not in stage, f"Unexpected predictions on {name}")
        return set()
    _predictions(name, stage, arrays)
    if name == "adb":
        require(fits == 1, "Successful ADB requires its own fit attempt")
    elif name == "d18_baseline":
        # A fallback must use the sampled labels, including repeated rows.
        order = np.argsort(arrays["train_ordinals"])
        positions = np.searchsorted(arrays["train_ordinals"][order], arrays["d18_fit_ordinals"])
        fit_labels = arrays["train_y"][order[positions]]
        _family_method(name, family, stage, {**arrays, "train_y": fit_labels})
    elif name in ("baseline", "reweighing"):
        _family_method(name, family, stage, arrays)
    return set(stage["output_sha256"])


def _rates(cost, arrays):
    """Recompute AIF360's unweighted validation costs, including out-of-range mix rates.

    Preserve the library's order of operations, including summation over the
    repeated group base rate. A tiny difference can change an infinite rate.
    """
    y, a = arrays["validation_y"], arrays["validation_a"]
    clipped = np.clip(arrays["adb_validation_scores"].astype(float), .001, .999)
    base, actual, trivial = {}, {}, {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for g in (0, 1):
            labels = y[a == g]
            base[g] = np.sum(labels, dtype=np.float64) / len(labels)
            scores = clipped[a == g]
            for values, result in ((scores, actual), (np.full_like(scores, base[g]), trivial)):
                fpr = values[labels == 0].sum() / np.sum(labels == 0)
                fnr = (1. - values[labels == 1]).sum() / np.sum(labels == 1)
                weighted = .5 * fpr * (1. - base[g]) + .5 * fnr * base[g]
                result[g] = {"fpr": fpr, "fnr": fnr, "weighted": weighted}[cost]
        group = 1 if actual[0] > actual[1] else 0
        mix = {0: 0., 1: 0.}
        mix[group] = (actual[1 - group] - actual[group]) / (trivial[group] - actual[group])
    return {key: {str(g): _finite_or_description(v) for g, v in rates.items()}
            for key, rates in (("mix_rates", mix), ("base_rates", base))}


def _identity(name, stage, expected):
    require(canonical_hash(stage["identity"]) == stage["run_id"] == canonical_hash(expected),
            f"{name} identity differs from its recipe or parent")


def _audit_ladder(task, prepared, stages, arrays, common, baseline):
    seeds = task["seed_roles"]
    _identity("baseline", stages["baseline"], baseline)
    weights = _weights(arrays)
    rw, adb = stages["reweighing"], stages["adb"]
    require(_seconds(rw["weight_transform_seconds"]), "Invalid weight transform timing")
    require(all((s["status"] == "blocked") == (weights is None) for s in (rw, adb)),
            "Reweighing or ADB availability differs from the training weights")
    if weights is None:
        require(rw["reason"] == adb["reason"] and rw["reason"].startswith("Reweighing transform failed: "),
                "Missing shared weight transform failure")
    _identity("reweighing", rw, {**baseline, "method": "reweighing", "weight_sha256": weights})
    large = len(arrays["train_y"]) > 30000
    _identity("adb", adb, {**common, "method": "adb", "training_seed": seeds["adb_training_seed"],
                           "weight_sha256": weights, "num_epochs": 150 if large else 50,
                           "batch_size": 512 if large else 256, "hidden_units": 200,
                           "archived_subprocess_sha256": prepared.metadata["adb_subprocess_sha256"]})
    parent = canonical_hash({"run_id": adb["run_id"], "output_sha256": adb.get("output_sha256")})
    require(adb["parent_artifact_id"] == parent, "ADB parent differs from its saved predictions")
    for name in CANDIDATES:
        stage, cost = stages[name], name.removeprefix("ceo_")
        candidate = ceo_candidate_identity(parent_id=parent, partition_id=task["partition_id"],
                                           implementation_id=common["implementation_id"],
                                           cost_constraint=cost, prediction_seed=seeds["prediction_seed"])
        _identity(name, stage, {k: v for k, v in candidate.items() if k != "candidate_id"})
        require((stage["status"] == "blocked") == (adb["status"] != "success"),
                f"{name} availability differs from its ADB parent")
        if stage["status"] == "success" or "ceo_parameters" in stage:
            require(canonical_hash(stage.get("ceo_parameters")) == canonical_hash(_rates(cost, arrays)),
                    f"{name} validation rates differ")
        if stage["status"] == "success":
            _replay_candidate(name, {"raw_parameters": stage["ceo_parameters"],
                                     "prediction_seed": seeds["prediction_seed"]}, arrays)

    # Recreate every selection diagnostic from validation, even when a failed
    # candidate is skipped, support forces fallback or a predictor blocks it.
    replay = {k: stages[k] for k in HISTORICAL if k != "historical_guard"}
    _run_guard(replay, arrays, common, prepared)
    guard = stages["historical_guard"]
    replay["historical_guard"]["elapsed_seconds"] = guard["elapsed_seconds"]
    require(canonical_hash(guard) == canonical_hash(replay["historical_guard"]),
            "Historical guard differs from validation-only replay")


def audit_stages(task, prepared, meta, arrays):
    """Authenticate stage records after the caller verifies inputs and the adapter runtime."""
    rung, stages = task["rung"], meta["stages"]
    names = ("d18_baseline",) if rung == "d18" else HISTORICAL
    require(set(stages) == set(names), "Unexpected Track L stage inventory")
    common = {k: task[k] for k in ("dataset", "family", "legacy_seed")}
    common.update(implementation_id=meta["implementation_id"], preparation_id=canonical_hash(prepared.metadata))
    fields = ("ordinals", "y", "a")
    if rung not in ("historical", "d18"):
        common["rung"] = rung
        fields += ("legacy_y", "source_label")
    keys = {f"{p}_{field}" for p in PARTITIONS for field in fields}
    for name in names:
        keys.update(_check_stage(name, stages[name], task["family"], arrays))
    require(type(meta["predictor_fit_attempts"]) is int and
            meta["predictor_fit_attempts"] == sum(s["predictor_fit_attempts"] for s in stages.values()),
            "Total predictor fit attempts differ")
    baseline = {**common, "method": "baseline", "training_seed": task["seed_roles"]["training_seed"]}
    if rung == "d18":
        keys.add("d18_fit_ordinals")
        require(meta["comparator_baseline_id"] == canonical_hash(baseline), "Different D18 comparator baseline")
        _identity("d18_baseline", stages["d18_baseline"],
                  {**baseline, "method": "d18_baseline", "sampler_seed": task["seed_roles"]["sampler_seed"],
                   "training_order_sha256": _row_digest(arrays["d18_fit_ordinals"])})
    else:
        if "reweighing_weights" in arrays:
            keys.add("reweighing_weights")
        _audit_ladder(task, prepared, stages, arrays, common, baseline)
    require(set(arrays) == keys, "Unexpected Track L array inventory")
    if rung in DESCRIPTIONS:
        require(meta.get("truthful_outputs") == DESCRIPTIONS[rung](meta, arrays),
                "Declared output references differ from the realized stages")
    else:
        require("truthful_outputs" not in meta, "Unexpected output descriptions for this rung")
