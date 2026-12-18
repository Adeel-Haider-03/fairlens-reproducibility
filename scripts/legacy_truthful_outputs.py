"""Resolve each Track L reported method to the stage that actually produced its output."""
from collections import Counter

import numpy as np

from research.artifacts import canonical_hash
from research.evaluation import evaluate_predictions
from scripts.legacy_pilot_audit import CANDIDATES, HISTORICAL, _array_hash, _check_lineage, _require, _verify_guard


RUNG = "single_protected_and_truthful_labels"
FAMILIES = ("RF", "XGBoost", "LightGBM", "TabNet")
HELD_OUT = ("validation", "test")


def _predictions(name, stage, arrays):
    """Authenticate all four saved arrays before returning any reference to them."""
    digests, refs = {}, {}
    for part in HELD_OUT:
        refs[part] = {}
        size = len(arrays[f"{part}_ordinals"])
        for field in ("labels", "scores"):
            key = f"{name}_{part}_{field}"
            _require(key in arrays, f"Missing prediction array {key}")
            a = np.asarray(arrays[key])
            _require(a.shape == (size,) and a.dtype.kind in "biuf" and np.isfinite(a).all(),
                     f"Invalid {key} values or row count")
            valid = np.isin(a, [0, 1]).all() if field == "labels" else ((a >= 0) & (a <= 1)).all()
            _require(valid, f"Invalid binary decision or score in {key}")
            digests[key] = _array_hash(a)
            refs[part][field] = {"array": key, "sha256": digests[key]}
    _require(stage.get("output_sha256") == digests, f"Prediction digest differs for {name}")
    return refs


def _family_method(name, family, stage, arrays):
    fallback = stage.get("majority_fallback")
    nominal = family if name == "baseline" else f"RW-{family}"
    y = np.asarray(arrays["train_y"])
    _require(y.ndim == 1 and len(y) > 0 and np.isin(y, [0, 1]).all(), "Invalid training labels")
    if fallback is None:
        _require(np.unique(y).size == 2 and stage["predictor_fit_attempts"] == 1,
                 f"Missing {name} estimator fit or unreported single-class fallback")
        return nominal, None
    if len(np.unique(y)) == 1:
        _require(fallback == {"reason": "single training class"} and stage["predictor_fit_attempts"] == 0,
                 f"Unsubstantiated {name} single-class fallback")
    else:
        _require(family != "TabNet" and fallback.get("exception") == "ValueError" and
                 isinstance(fallback.get("reason"), str) and stage["predictor_fit_attempts"] == 1,
                 f"Unsubstantiated {name} fit-error fallback")
    majority = int(np.bincount(y.astype(int), minlength=2).argmax())
    for part in HELD_OUT:
        _require(np.all(arrays[f"{name}_{part}_labels"] == majority) and np.all(arrays[f"{name}_{part}_scores"] == .5),
                 f"{name} predictions differ from the declared majority fallback")
    return "training_majority", {"requested_method": nominal, **fallback}


def describe_outputs(metadata, arrays):
    """Build provenance from stage records and raw arrays, independently replaying the guard.

    A prediction reference identifies an existing NPZ member by name and digest.
    Baseline and RW fallback records retain the nominal predictor's attempt ID.
    A guard has its own policy ID and references the selected raw output.
    """
    stages, family = metadata["stages"], metadata["family"]
    _require(metadata["rung"] == metadata["branch"] == RUNG and family in FAMILIES,
             "Expected the single-protected-feature and truthful-labels rung")
    _require(set(stages) == set(HISTORICAL) and len({s["run_id"] for s in stages.values()}) == len(HISTORICAL),
             "Stage inventory or identities differ")
    _check_lineage(metadata, arrays)
    for name in ("baseline", "reweighing", "adb", "historical_guard"):
        _require(stages[name]["identity"].get("rung") == RUNG, f"{name} belongs to a different rung")
    expected_keys, result, validation = set(), {}, {}
    total_fits = 0
    for name in HISTORICAL:
        stage = stages[name]
        status, rid, fits = stage["status"], stage["run_id"], stage["predictor_fit_attempts"]
        _require(status in ("success", "failed", "blocked") and type(fits) is int and
                 fits in (0, 1) and (fits == 0 or (status != "blocked" and name in ("baseline", "adb", "reweighing"))),
                 f"Invalid status or fit attempts for {name}")
        if name in CANDIDATES:
            _require((status == "blocked") == (stages["adb"]["status"] != "success"),
                     f"Availability of {name} differs from its ADB score parent")
        total_fits += fits
        row = {"requested_stage": name, "run_id": rid, "status": status, "realized_method": None,
               "source_stage": None, "source_run_id": None, "source_artifact_id": None,
               "predictions": {}, "predictor_fit_attempts": fits}
        result[name] = row
        if name == "adb":
            row["classifier"] = {"algorithm": "AIF360 AdversarialDebiasing", "base_model_parent_run_id": None,
                                 "training_instance_weights_sha256": stage["identity"]["weight_sha256"],
                                 "classification_loss_uses_instance_weights": False}
        if name in CANDIDATES:
            row["calibration"] = {"constraint": name.removeprefix("ceo_"), "fit_partition": "validation",
                                  "score_parent_stage": "adb", "score_parent_run_id": stages["adb"]["run_id"],
                                  "score_parent_artifact_id": stage["identity"]["parent_id"],
                                  "score_parent_status": stages["adb"]["status"]}
            if status == "success":
                params = stage.get("ceo_parameters", {})
                _require(set(params) == {"mix_rates", "base_rates"} and
                         all(set(rates) == {"0", "1"} for rates in params.values()), "Missing raw CEO rates")
                rates = [v for by_group in params.values() for v in by_group.values()]
                _require(all(type(v) in (int, float) or v in ("NaN", "+Infinity", "-Infinity") for v in rates),
                         "Invalid CEO rate record")
                row["calibration"].update(
                    raw_parameters={key: dict(groups) for key, groups in params.items()},
                    rates_in_unit_interval=all(type(v) in (int, float) and 0 <= v <= 1 for v in rates))
        if name in ("baseline", "reweighing"):
            row["requested_family"] = family
            if name == "reweighing":
                row["requested_training_weights"] = {
                    "sha256": stage["identity"]["weight_sha256"],
                    "role": "weighted_sampling" if family == "TabNet" else "sample_weight"}
        if status == "blocked":
            _require(isinstance(stage.get("reason"), str) and stage["reason"], f"Missing blocking reason for {name}")
            row["reason"] = stage["reason"]
        if status == "failed":
            error = stage.get("error")
            _require(isinstance(error, dict) and error.get("type") and isinstance(error.get("message"), str),
                     f"Missing failure record for {name}")
            row["error"] = dict(error)
        if status != "success" or name == "historical_guard":
            _require("output_sha256" not in stage, f"Unexpected raw prediction checksum for {name}")
            continue
        row["predictions"] = _predictions(name, stage, arrays)
        row.update(source_stage=name, source_run_id=rid,
                   source_artifact_id=canonical_hash({"run_id": rid, "output_sha256": stage["output_sha256"]}))
        expected_keys.update(stage["output_sha256"])
        if name in ("baseline", "reweighing"):
            row["realized_method"], row["majority_fallback"] = _family_method(name, family, stage, arrays)
        elif name == "adb":
            _require(fits == 1, "Successful ADB requires an independent fit attempt")
            row["realized_method"] = "ADB"
        else:
            row["realized_method"] = "ADB+CEO-" + name.removeprefix("ceo_")
        if name in (*CANDIDATES, "reweighing"):
            validation[name] = {"validation": evaluate_predictions(arrays["validation_y"], arrays[f"{name}_validation_labels"],
                                                                   arrays["validation_a"])}

    _require(total_fits == metadata["predictor_fit_attempts"], "Total predictor attempts differ")
    output_keys = {k for k in arrays if k.endswith(tuple(f"_{p}_{v}" for p in HELD_OUT for v in ("labels", "scores")))}
    _require(output_keys == expected_keys, "Unexpected prediction arrays for stage statuses or guard")
    _verify_guard(stages, validation, arrays)
    guard = stages["historical_guard"]
    view = result["historical_guard"]
    selected = guard["selected_stage"]
    view["selection"] = {"partition": "validation", "selected_stage": selected,
                         "selected_run_id": guard["selected_run_id"], "triggers": list(guard["triggers"])}
    if selected is not None:
        chosen = result[selected]
        _require(chosen["status"] == "success" and guard["selected_run_id"] == chosen["run_id"],
                 "Guard points to unavailable or mismatched raw output")
        for key in ("realized_method", "source_stage", "source_run_id", "source_artifact_id", "predictions"):
            view[key] = chosen[key]
    return result


def verify_truthful_outputs(metadata, arrays):
    """Compare every declared method, reference and decision to independent reconstruction."""
    resolved = describe_outputs(metadata, arrays)
    _require(metadata.get("truthful_outputs") == resolved, "Reported output lineage differs from saved evidence")
    return {"stages_verified": len(resolved), "status_counts": dict(Counter(r["status"] for r in resolved.values())),
            "raw_prediction_stages": sum(r["source_stage"] == name for name, r in resolved.items())}
