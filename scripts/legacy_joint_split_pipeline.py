"""Fit and replay Track L on the ordered train, validation and test rows of a reviewed split."""
from collections import Counter
import os
from time import perf_counter

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.evaluation import evaluate_predictions
from research.splits import split_indices
from scripts import legacy_compatibility as legacy
from scripts import legacy_separated_rng as rng
from scripts.legacy_german_group_audit import _replay_candidate
from scripts.legacy_pilot_audit import CANDIDATES, HISTORICAL, PARTITIONS, _require, _verify_guard
from scripts.legacy_rng_audit import _calibration, _weights
from scripts.legacy_rung_protocol import ceo_candidate_identity, resolve_rung
from scripts.legacy_truthful_outputs import HELD_OUT, _family_method, _predictions
from scripts.run_measured_pilot import ROOT, sha


RUNG = "joint_60_20_20_split"
PREDICTORS = ("baseline", "reweighing", "adb")
VECTOR_FIELDS = ("ordinals", "y", "a", "legacy_y", "source_label")


def _implementation():
    from scripts.legacy_joint_split import ADAPTER_SOURCES
    sources = {p: sha(ROOT / p) for p in ADAPTER_SOURCES}
    identity = {"rung": RUNG, "sources": sources, "reference": capture_provenance(),
                "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")}
    return sources, canonical_hash(identity)


def _identities(meta, weight_id):
    prep, roles = meta["preparation"], meta["seed_roles"]
    common = {k: meta[k] for k in ("dataset", "legacy_seed", "family", "rung", "implementation_id")}
    common["preparation_id"] = canonical_hash(prep)
    large = prep["partition_rows"]["train"] > 30000
    expected = {"baseline": {**common, "method": "baseline", "training_seed": roles["training_seed"]},
                "reweighing": {**common, "method": "reweighing", "training_seed": roles["training_seed"], "weight_sha256": weight_id},
                "adb": {**common, "method": "adb", "training_seed": roles["adb_training_seed"], "weight_sha256": weight_id,
                        "num_epochs": 150 if large else 50, "batch_size": 512 if large else 256, "hidden_units": 200,
                        "archived_subprocess_sha256": prep["adb_subprocess_sha256"]}}
    return common, expected


def _candidates(meta, parent_id):
    for cost in legacy.CONSTRAINTS:
        candidate = ceo_candidate_identity(parent_id=parent_id, partition_id=meta["preparation"]["partition_id"],
                                           implementation_id=meta["implementation_id"], cost_constraint=cost,
                                           prediction_seed=meta["seed_roles"]["prediction_seed"])
        yield cost, {k: v for k, v in candidate.items() if k != "candidate_id"}


def run_joint_split(prepared, family):
    """Run one family with train-only fitting and validation-only calibration and selection."""
    from scripts.legacy_joint_split import PreparedJointSplit
    prep = prepared.metadata
    _require(isinstance(prepared, PreparedJointSplit) and prep.get("rung") == RUNG,
             "Expected a verified joint-split preparation")
    worker = rng._checked_worker(prepared)
    ds, seed = prep["dataset"], prep["legacy_seed"]
    roles = resolve_rung(ds, family, seed, RUNG)
    _require(prep["rng_seeds"] == {k: roles[k] for k in rng.SEED_ROLES} and prep["split_seed"] == roles["split_seed"],
             "Joint split, training or prediction seed differs")
    arrays, stages = {}, {}
    for name, part in prepared.parts.items():
        ly, source = prepared.legacy_labels[name], prepared.source_labels[name]
        target = prep["target_mapping"]
        _require(np.isin(source, target["allowed_values"]).all() and np.array_equal(np.isin(source, target["favorable_values"]), part.y)
                 and np.array_equal(ly, part.y if ds == "adult" else 1 - part.y),
                 f"{name} original and favorable labels differ")
        arrays.update({f"{name}_{field}": value for field, value in zip(VECTOR_FIELDS, (part.rows, part.y, part.a, ly, source))})
    sources, implementation = _implementation()
    meta = {"dataset": ds, "legacy_seed": seed, "family": family, "rung": RUNG, "branch": RUNG,
            "model_seed": roles["training_seed"], "seed_roles": roles, "preparation": prep, "stages": stages,
            "implementation_id": implementation, "source_files_sha256": sources}
    common, before = _identities(meta, None)
    fit_seed = roles["training_seed"]
    legacy._run_stage("baseline", before["baseline"], stages, arrays, prepared,
                      lambda s: rng._family_predictions(prepared, family, None, fit_seed, s))
    start = perf_counter()
    failure = None
    try:
        weights = rng._weights(prepared)
        weight_id = legacy._array_hash(weights)
        arrays["reweighing_weights"] = weights
    except Exception as exc:
        weights, weight_id = None, None
        failure = f"Reweighing transform failed: {type(exc).__name__}: {exc}"
    elapsed = perf_counter() - start
    _, predictors = _identities(meta, weight_id)
    legacy._run_stage("reweighing", predictors["reweighing"], stages, arrays, prepared,
                      lambda s: rng._family_predictions(prepared, family, weights, fit_seed, s), blocked=failure)
    stages["reweighing"]["weight_transform_seconds"] = elapsed
    legacy._run_stage("adb", predictors["adb"], stages, arrays, prepared,
                      lambda s: legacy._adversary(rng._legacy_inputs(worker, roles["adb_training_seed"]), family, weights, s),
                      blocked=failure)
    adb = stages["adb"]
    parent = canonical_hash({"run_id": adb["run_id"], "output_sha256": adb.get("output_sha256")})
    adb["parent_artifact_id"] = parent
    prediction_input = rng._legacy_inputs(prepared, roles["prediction_seed"])
    for cost, candidate in _candidates(meta, parent):
        legacy._run_stage(f"ceo_{cost}", candidate, stages, arrays, prepared,
                          lambda s: legacy._ceo(prediction_input, arrays, cost, s),
                          blocked=None if adb["status"] == "success" else "ADB parent unavailable")
    rng._run_guard(stages, arrays, common, prepared)
    meta["predictor_fit_attempts"] = sum(s["predictor_fit_attempts"] for s in stages.values())
    meta["truthful_outputs"] = describe_joint_outputs(meta, arrays)
    return meta, arrays


def _verify_identities(meta, arrays):
    prep, stages = meta["preparation"], meta["stages"]
    roles = resolve_rung(meta["dataset"], meta["family"], meta["legacy_seed"], RUNG)
    _require(meta["branch"] == meta["rung"] == prep["rung"] == RUNG and prep["dataset"] == meta["dataset"] and
             prep["legacy_seed"] == meta["legacy_seed"] and roles == meta["seed_roles"] and
             roles["training_seed"] == meta["model_seed"] and roles["split_seed"] == prep["split_seed"] and
             prep["rng_seeds"] == {k: roles[k] for k in rng.SEED_ROLES}, "Invalid joint split or RNG roles")
    _require(set(stages) == set(HISTORICAL), "Unexpected joint-split stage inventory")
    weight_id = _weights(arrays)
    common, expected = _identities(meta, weight_id)
    adb = stages["adb"]
    parent = canonical_hash({"run_id": adb["run_id"], "output_sha256": adb.get("output_sha256")})
    _require(parent == adb["parent_artifact_id"] and stages["baseline"]["status"] != "blocked" and
             all((stages[k]["status"] == "blocked") == (weight_id is None) for k in ("reweighing", "adb")),
             "Unexpected predictor dependency or weight identity")
    sources = {"fallback": stages["reweighing"]["run_id"]}
    for cost, candidate in _candidates(meta, parent):
        name = f"ceo_{cost}"
        expected[name] = candidate
        sources[cost] = canonical_hash(candidate)
        _require((stages[name]["status"] == "blocked") == (adb["status"] != "success"),
                 f"{name} availability differs from its ADB parent")
    if stages["historical_guard"]["status"] == "blocked":
        sources = {k: stages[k]["run_id"] for k in HISTORICAL if k != "historical_guard"}
    expected["historical_guard"] = {**common, "method": "historical_guard", "source_run_ids": sources}
    for name, identity in expected.items():
        _require(stages[name]["identity"] == identity and stages[name]["run_id"] == canonical_hash(identity),
                 f"{name} identity differs from joint partition and seed assignment")
    return roles


def describe_joint_outputs(meta, arrays):
    """Bind raw scores, actual methods and the guard's chosen source to the split-specific stage IDs."""
    roles = _verify_identities(meta, arrays)
    stages, family = meta["stages"], meta["family"]
    outputs, validation = {}, {}
    keys = {f"{p}_{field}" for p in PARTITIONS for field in VECTOR_FIELDS}
    if "reweighing_weights" in arrays:
        keys.add("reweighing_weights")
    for name in HISTORICAL:
        stage = stages[name]
        status, fits = stage["status"], stage["predictor_fit_attempts"]
        _require(status in ("success", "failed", "blocked") and type(fits) is int and fits in (0, 1) and
                 (fits == 0 or (name in PREDICTORS and status != "blocked")), f"Invalid {name} status or fit count")
        row = {"requested_stage": name, "run_id": stage["run_id"], "status": status, "predictor_fit_attempts": fits,
               "realized_method": None, "source_stage": None, "source_run_id": None, "source_artifact_id": None,
               "predictions": {}}
        outputs[name] = row
        if name in ("baseline", "reweighing"):
            row.update(requested_family=family, training_seed=roles["training_seed"])
            if name == "reweighing":
                row["requested_training_weights"] = {"sha256": stage["identity"]["weight_sha256"],
                                                     "role": "weighted_sampling" if family == "TabNet" else "sample_weight"}
        elif name == "adb":
            row["classifier"] = {"algorithm": "AIF360 AdversarialDebiasing", "base_model_parent_run_id": None,
                                 "training_seed": roles["adb_training_seed"], "classification_loss_uses_instance_weights": False,
                                 "training_instance_weights_sha256": stage["identity"]["weight_sha256"]}
        elif name in CANDIDATES:
            row["calibration"] = _calibration(name, stages, roles)
        if status == "failed":
            error = stage.get("error", {})
            _require(error.get("type") and isinstance(error.get("message"), str), f"Missing {name} failure")
            row["error"] = dict(error)
        if status == "blocked":
            _require(isinstance(stage.get("reason"), str) and stage["reason"], f"Missing {name} blocking reason")
            row["reason"] = stage["reason"]
        if status != "success" or name == "historical_guard":
            _require("output_sha256" not in stage, f"Unexpected {name} raw output")
            continue
        artifact = canonical_hash({"run_id": stage["run_id"], "output_sha256": stage["output_sha256"]})
        row.update(source_stage=name, source_run_id=stage["run_id"], source_artifact_id=artifact,
                   predictions=_predictions(name, stage, arrays))
        keys.update(stage["output_sha256"])
        if name in ("baseline", "reweighing"):
            row["realized_method"], row["majority_fallback"] = _family_method(name, family, stage, arrays)
        elif name == "adb":
            _require(fits == 1, "Missing successful ADB fit")
            row["realized_method"] = "ADB"
        else:
            _replay_candidate(name, row["calibration"], arrays)
            row["realized_method"] = "ADB+CEO-" + name.removeprefix("ceo_")
        if name in (*CANDIDATES, "reweighing"):
            validation[name] = {"validation": evaluate_predictions(arrays["validation_y"], arrays[f"{name}_validation_labels"],
                                                                    arrays["validation_a"])}
    _require(set(arrays) == keys and sum(s["predictor_fit_attempts"] for s in stages.values()) == meta["predictor_fit_attempts"],
             "Different raw array inventory or predictor fit count")
    _verify_guard(stages, validation, arrays)
    guard = stages["historical_guard"]
    chosen = guard["selected_stage"]
    row = outputs["historical_guard"]
    row["selection"] = {"partition": "validation", "selected_stage": chosen, "selected_run_id": guard["selected_run_id"],
                        "triggers": list(guard["triggers"])}
    if chosen is not None:
        observed = guard["diagnostics"]["validation"]
        counts = {str(g): int(np.count_nonzero(arrays["validation_a"] == g)) for g in (0, 1)}
        _require(observed["sample_ids"] == arrays["validation_ordinals"].astype(str).tolist() and
                 observed["row_count"] == len(arrays["validation_y"]) and observed["group_counts"] == counts and
                 guard["diagnostics"]["support_gate"]["value"] == min(counts.values()) and
                 guard["diagnostics"]["support_gate"]["passed"] == (min(counts.values()) >= 50),
                 "Guard used different validation rows or support")
        for field in ("source_stage", "source_run_id", "source_artifact_id", "realized_method", "predictions"):
            row[field] = outputs[chosen][field]
    return outputs


def verify_joint_outputs(meta, arrays, previous, data, spec, manifest):
    """Rebuild train-only preparation, check original ordered row IDs, and replay masked evaluation."""
    from scripts.legacy_joint_split import apply_joint_split

    expected = apply_joint_split(previous, data, spec, manifest)
    _require(meta["preparation"] == expected.metadata and meta["preparation"]["split_manifest_id"] == manifest["manifest_id"],
             "Saved preparation differs from the reviewed joint split")
    sources, implementation = _implementation()
    _require(meta["source_files_sha256"] == sources and meta["implementation_id"] == implementation,
             "Joint-split runtime or source identity differs")
    source = np.asarray(data.metadata["original_labels"], dtype=str)
    for p, rows in split_indices(manifest, data).items():
        labels = data.labels[rows]
        legacy_labels = labels if data.dataset_id == "adult" else 1 - labels
        vectors = (rows, labels, data.groups[rows], legacy_labels, source[rows])
        for field, values in zip(VECTOR_FIELDS, vectors):
            key = f"{p}_{field}"
            _require(key in arrays and np.array_equal(arrays[key], values), f"Saved {key} differs from manifest/source rows")
            bound = expected.parts[p]
            actual = {"ordinals": bound.rows, "y": bound.y, "a": bound.a,
                      "legacy_y": expected.legacy_labels[p], "source_label": expected.source_labels[p]}[field]
            _require(legacy._array_hash(arrays[key]) == legacy._array_hash(actual), f"Saved {key} representation differs")
    outputs = describe_joint_outputs(meta, arrays)
    _require(meta["truthful_outputs"] == outputs, "Declared output descriptions differ")
    metrics = {name: {p: evaluate_predictions(arrays[f"{p}_y"], arrays[f"{name}_{p}_labels"], arrays[f"{p}_a"],
                                              arrays[f"{name}_{p}_scores"], score_semantics="outcome_probability")
                      for p in HELD_OUT} for name, output in outputs.items() if output["source_stage"] == name}
    return metrics, {"rung": RUNG, "partition_id": expected.metadata["partition_id"], "split_manifest_id": manifest["manifest_id"],
                     "rng_seeds": expected.metadata["rng_seeds"], "status_counts": dict(Counter(v["status"] for v in outputs.values())),
                     "predictor_fit_attempts": meta["predictor_fit_attempts"], "raw_prediction_stages": len(metrics)}
