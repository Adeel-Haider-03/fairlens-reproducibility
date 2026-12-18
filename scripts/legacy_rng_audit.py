"""Replay separated training and prediction seed identities against saved Track L outputs."""
from collections import Counter
import math
import os

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.evaluation import evaluate_predictions
from scripts.legacy_pilot_audit import CANDIDATES, HISTORICAL, PARTITIONS, _array_hash, _require, _verify_guard
from scripts.legacy_rung_protocol import ceo_candidate_identity, resolve_rung
from scripts.legacy_training_preprocessing import _verify_prepared
from scripts.legacy_truthful_outputs import HELD_OUT, RUNG as PREVIOUS_RUNG, _family_method, _predictions
from scripts.run_measured_pilot import ROOT, sha


RUNG = "separated_rng"
SEED_KEYS = ("split_seed", "training_seed", "adb_training_seed", "prediction_seed")


def _weights(arrays):
    if "reweighing_weights" not in arrays:
        return None
    groups, labels = np.asarray(arrays["train_a"]), np.asarray(arrays["train_y"])
    _require(groups.shape == labels.shape and labels.ndim == 1 and np.isin(groups, [0, 1]).all() and
             np.isin(labels, [0, 1]).all(), "Invalid reweighing training vectors")
    g, y = groups.astype(int), labels.astype(int)
    counts = np.bincount(2*g + y, minlength=4).reshape(2, 2).astype(float)
    expected = counts.sum(axis=1)[g] * counts.sum(axis=0)[y] / (len(y) * counts[g, y])
    w = arrays["reweighing_weights"]
    _require(np.array_equal(w, expected), "Saved weights differ from the actual training group and label counts")
    return _array_hash(w)


def _identities(meta, arrays):
    ds, seed, family = meta["dataset"], meta["legacy_seed"], meta["family"]
    roles = resolve_rung(ds, family, seed, RUNG)
    prep, stages = meta["preparation"], meta["stages"]
    _require(meta["rung"] == meta["branch"] == prep["rung"] == RUNG and
             prep["dataset"] == ds and prep["legacy_seed"] == seed and
             meta["model_seed"] == roles["training_seed"] and meta["seed_roles"] == roles and
             prep["rng_seeds"] == {k: roles[k] for k in SEED_KEYS}, "Separated RNG roles or preparation differ")
    _require(set(stages) == set(HISTORICAL), "Incomplete separated-RNG stage inventory")
    common = {"dataset": ds, "legacy_seed": seed, "family": family, "rung": RUNG,
              "implementation_id": meta["implementation_id"], "preparation_id": canonical_hash(prep)}
    w = _weights(arrays)
    n = len(arrays["train_y"])
    expected = {
        "baseline": {**common, "method": "baseline", "training_seed": roles["training_seed"]},
        "reweighing": {**common, "method": "reweighing", "training_seed": roles["training_seed"], "weight_sha256": w},
        "adb": {**common, "method": "adb", "training_seed": roles["adb_training_seed"], "weight_sha256": w,
                "num_epochs": 150 if n > 30000 else 50, "batch_size": 512 if n > 30000 else 256,
                "hidden_units": 200, "archived_subprocess_sha256": prep["adb_subprocess_sha256"]},
    }
    adb = stages["adb"]
    parent = canonical_hash({"run_id": adb["run_id"], "output_sha256": adb.get("output_sha256")})
    _require(adb["parent_artifact_id"] == parent, "ADB parent artifact differs")
    for name in CANDIDATES:
        candidate = ceo_candidate_identity(parent_id=parent, partition_id=prep["partition_id"], implementation_id=meta["implementation_id"],
                                           cost_constraint=name.removeprefix("ceo_"), prediction_seed=roles["prediction_seed"])
        expected[name] = {k: v for k, v in candidate.items() if k != "candidate_id"}
        _require((stages[name]["status"] == "blocked") == (adb["status"] != "success"), "CEO availability differs from ADB")
    _require(all((stages[k]["status"] == "blocked") == (w is None) for k in ("adb", "reweighing")),
             "Weight availability differs from raw predictor statuses")
    refs = {k.removeprefix("ceo_"): stages[k]["run_id"] for k in CANDIDATES}
    refs["fallback"] = stages["reweighing"]["run_id"]
    if stages["historical_guard"]["status"] == "blocked":
        refs = {k: stages[k]["run_id"] for k in HISTORICAL if k != "historical_guard"}
    expected["historical_guard"] = {**common, "method": "historical_guard", "source_run_ids": refs}
    for name, identity in expected.items():
        _require(stages[name]["identity"] == identity and stages[name]["run_id"] == canonical_hash(identity),
                 f"{name} seed, parent or run identity differs")
    return roles


def _calibration(name, stages, roles):
    stage, adb = stages[name], stages["adb"]
    result = {"constraint": name.removeprefix("ceo_"), "fit_partition": "validation",
              "prediction_seed": roles["prediction_seed"], "score_parent_stage": "adb", "score_parent_run_id": adb["run_id"],
              "score_parent_artifact_id": adb["parent_artifact_id"], "score_parent_status": adb["status"]}
    if stage["status"] == "success":
        params = stage.get("ceo_parameters", {})
        _require(set(params) == {"mix_rates", "base_rates"} and all(set(v) == {"0", "1"} for v in params.values()),
                 "Missing raw CEO rates")
        rates = [x for group_rates in params.values() for x in group_rates.values()]
        _require(all((type(x) in (float, int) and math.isfinite(x)) or x in ("NaN", "+Infinity", "-Infinity") for x in rates),
                 "Invalid raw CEO rate")
        result.update(raw_parameters={k: dict(v) for k, v in params.items()},
                      rates_in_unit_interval=all(type(x) in (float, int) and 0 <= x <= 1 for x in rates))
    return result


def describe_rng_outputs(metadata, arrays):
    """Describe actual outputs and selected raw array references using the new run IDs."""
    roles = _identities(metadata, arrays)
    family, stages = metadata["family"], metadata["stages"]
    descriptions, val = {}, {}
    keys = {f"{p}_{field}" for p in PARTITIONS for field in ("ordinals", "y", "a", "legacy_y", "source_label")}
    if "reweighing_weights" in arrays:
        keys.add("reweighing_weights")
    for name in HISTORICAL:
        s = stages[name]
        status, rid, fits = s["status"], s["run_id"], s["predictor_fit_attempts"]
        _require(status in ("success", "failed", "blocked") and type(fits) is int and fits in (0, 1)
                 and (fits == 0 or (name in ("baseline", "reweighing", "adb") and status != "blocked")),
                 f"Invalid {name} fit attempts or status")
        d = {"requested_stage": name, "run_id": rid, "status": status, "predictor_fit_attempts": fits,
             "realized_method": None, "source_stage": None, "source_run_id": None, "source_artifact_id": None, "predictions": {}}
        descriptions[name] = d
        if name in ("baseline", "reweighing"):
            d.update(requested_family=family, training_seed=roles["training_seed"])
            if name == "reweighing":
                d["requested_training_weights"] = {"sha256": s["identity"]["weight_sha256"],
                                                   "role": "weighted_sampling" if family == "TabNet" else "sample_weight"}
        elif name == "adb":
            d["classifier"] = {"algorithm": "AIF360 AdversarialDebiasing", "base_model_parent_run_id": None,
                               "training_seed": roles["adb_training_seed"], "training_instance_weights_sha256": s["identity"]["weight_sha256"],
                               "classification_loss_uses_instance_weights": False}
        elif name in CANDIDATES:
            d["calibration"] = _calibration(name, stages, roles)
        if status == "failed":
            error = s.get("error", {})
            _require(error.get("type") and isinstance(error.get("message"), str), f"Missing {name} failure")
            d["error"] = dict(error)
        if status == "blocked":
            _require(isinstance(s.get("reason"), str) and s["reason"], f"Missing {name} blocked reason")
            d["reason"] = s["reason"]
        if status != "success" or name == "historical_guard":
            _require("output_sha256" not in s, f"Unexpected {name} prediction checksums")
            continue
        d.update(predictions=_predictions(name, s, arrays), source_stage=name, source_run_id=rid,
                 source_artifact_id=canonical_hash({"run_id": rid, "output_sha256": s["output_sha256"]}))
        keys.update(s["output_sha256"])
        if name in ("baseline", "reweighing"):
            d["realized_method"], d["majority_fallback"] = _family_method(name, family, s, arrays)
        elif name == "adb":
            _require(fits == 1, "Missing ADB predictor fit")
            d["realized_method"] = "ADB"
        else:
            d["realized_method"] = "ADB+CEO-" + name.removeprefix("ceo_")
        if name in (*CANDIDATES, "reweighing"):
            val[name] = {"validation": evaluate_predictions(arrays["validation_y"], arrays[f"{name}_validation_labels"],
                                                            arrays["validation_a"])}
    _require(set(arrays) == keys and metadata["predictor_fit_attempts"] == sum(s["predictor_fit_attempts"] for s in stages.values()),
             "Output inventory or total predictor attempts differ")
    _verify_guard(stages, val, arrays)
    guard, d = stages["historical_guard"], descriptions["historical_guard"]
    selected = guard["selected_stage"]
    d["selection"] = {"partition": "validation", "selected_stage": selected, "selected_run_id": guard["selected_run_id"],
                      "triggers": list(guard["triggers"])}
    if selected is not None:
        for field in ("realized_method", "source_stage", "source_run_id", "source_artifact_id", "predictions"):
            d[field] = descriptions[selected][field]
    return descriptions


def verify_rng_outputs(metadata, arrays, previous_single_prepared):
    """Check the predecessor, exact seed assignment, saved outcomes, private metrics and guard."""
    from scripts.legacy_separated_rng import ADAPTER_SOURCES
    from scripts.legacy_single_protected import _worker_inputs

    prior = previous_single_prepared
    _require(prior.metadata["rung"] == PREVIOUS_RUNG and prior.prepared_id == canonical_hash(prior.metadata),
             "Invalid preceding single-copy preparation")
    _verify_prepared(prior)
    _, actual_boundary = _worker_inputs(prior)
    _require(actual_boundary == prior.metadata["adb_boundary"] and canonical_hash(actual_boundary) == prior.metadata["adb_boundary_id"],
             "Preceding ADB boundary differs")
    roles = resolve_rung(metadata["dataset"], metadata["family"], metadata["legacy_seed"], RUNG)
    expected = {**prior.metadata, "rung": RUNG, "single_preparation_id": prior.prepared_id,
                "rng_seeds": {k: roles[k] for k in SEED_KEYS}}
    _require(metadata["preparation"] == expected, "Separated preparation changed outside declared RNG roles")
    for p in PARTITIONS:
        part = prior.parts[p]
        for k, source in (("ordinals", part.rows), ("y", part.y), ("a", part.a),
                          ("source_label", prior.source_labels[p]), ("legacy_y", prior.legacy_labels[p])):
            _require(_array_hash(arrays[f"{p}_{k}"]) == _array_hash(source), f"Preceding {p}_{k} vector changed")
    sources = {p: sha(ROOT / p) for p in ADAPTER_SOURCES}
    runtime = {"rung": RUNG, "sources": sources, "reference": capture_provenance(),
               "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")}
    _require(metadata["source_files_sha256"] == sources and metadata["implementation_id"] == canonical_hash(runtime),
             "Different separated-RNG runtime or implementation")
    outputs = describe_rng_outputs(metadata, arrays)
    _require(outputs == metadata.get("truthful_outputs"), "Declared output provenance differs from saved evidence")
    metrics = {name: {p: evaluate_predictions(arrays[f"{p}_y"], arrays[f"{name}_{p}_labels"], arrays[f"{p}_a"],
                                              arrays[f"{name}_{p}_scores"], score_semantics="outcome_probability")
                      for p in HELD_OUT} for name, d in outputs.items() if d["source_stage"] == name}
    return metrics, {"rung": RUNG, "partition_id": expected["partition_id"], "adb_boundary_id": expected["adb_boundary_id"],
                     "rng_seeds": expected["rng_seeds"], "status_counts": dict(Counter(v["status"] for v in outputs.values())),
                     "predictor_fit_attempts": metadata["predictor_fit_attempts"], "raw_prediction_stages": len(metrics)}
