"""Replay German group correction outputs against source ages, the split and the seeded recipes."""
from collections import Counter
import os

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.evaluation import evaluate_predictions
from scripts.legacy_pilot_audit import CANDIDATES, HISTORICAL, PARTITIONS, _array_hash, _require, _verify_guard
from scripts.legacy_rng_audit import SEED_KEYS, _calibration, _weights
from scripts.legacy_rung_protocol import ceo_candidate_identity, resolve_rung
from scripts.legacy_truthful_outputs import HELD_OUT, _family_method, _predictions
from scripts.run_measured_pilot import ROOT, sha


RUNG = "german_group"


def _check_stage_identities(meta, arrays):
    prep, stages = meta["preparation"], meta["stages"]
    roles = resolve_rung(meta["dataset"], meta["family"], meta["legacy_seed"], RUNG)
    _require(meta["dataset"] == prep["dataset"] == "german" and
             meta["legacy_seed"] == prep["legacy_seed"] and meta["rung"] == meta["branch"] == prep["rung"] == RUNG and
             meta["seed_roles"] == roles and meta["model_seed"] == roles["training_seed"] and
             prep["rng_seeds"] == {key: roles[key] for key in SEED_KEYS}, "German group task or RNG roles differ")
    _require(set(stages) == set(HISTORICAL), "Unexpected German group stage inventory")
    common = {key: meta[key] for key in ("dataset", "family", "legacy_seed", "rung", "implementation_id")}
    common["preparation_id"] = canonical_hash(prep)
    weights = _weights(arrays)
    large = len(arrays["train_y"]) > 30000
    expected = {
        "baseline": {**common, "method": "baseline", "training_seed": roles["training_seed"]},
        "reweighing": {**common, "method": "reweighing", "training_seed": roles["training_seed"], "weight_sha256": weights},
        "adb": {**common, "method": "adb", "training_seed": roles["adb_training_seed"], "weight_sha256": weights,
                "num_epochs": 150 if large else 50, "batch_size": 512 if large else 256, "hidden_units": 200,
                "archived_subprocess_sha256": prep["adb_subprocess_sha256"]},
    }
    adb = stages["adb"]
    parent = canonical_hash({"run_id": adb["run_id"], "output_sha256": adb.get("output_sha256")})
    _require(adb["parent_artifact_id"] == parent, "Different ADB score parent")
    _require(stages["baseline"]["status"] != "blocked" and
             all((stages[k]["status"] == "blocked") == (weights is None) for k in ("reweighing", "adb")),
             "Raw predictor availability differs")
    guard_sources = {"fallback": stages["reweighing"]["run_id"]}
    for name in CANDIDATES:
        cost = name.removeprefix("ceo_")
        candidate = ceo_candidate_identity(parent_id=parent, partition_id=prep["partition_id"],
                                           implementation_id=meta["implementation_id"], cost_constraint=cost,
                                           prediction_seed=roles["prediction_seed"])
        expected[name] = {k: v for k, v in candidate.items() if k != "candidate_id"}
        guard_sources[cost] = candidate["candidate_id"]
        _require((stages[name]["status"] == "blocked") == (adb["status"] != "success"),
                 f"{name} availability differs from the ADB parent")
    if stages["historical_guard"]["status"] == "blocked":
        guard_sources = {name: stages[name]["run_id"] for name in HISTORICAL if name != "historical_guard"}
    expected["historical_guard"] = {**common, "method": "historical_guard", "source_run_ids": guard_sources}
    for name, identity in expected.items():
        _require(stages[name]["identity"] == identity and stages[name]["run_id"] == canonical_hash(identity),
                 f"{name} identity differs from the corrected group and seed recipe")
    return roles


def _replay_candidate(name, calibration, arrays):
    """Draw from the original AIF360 stream separately on validation and test using actual groups."""
    rates = calibration["raw_parameters"]
    for group in (0, 1):
        observed = arrays["validation_y"][arrays["validation_a"] == group]
        base = float(rates["base_rates"][str(group)])
        _require((base == observed.mean() if len(observed) else np.isnan(base)),
                 f"{name} base rate differs from the corrected validation group")
    for part in HELD_OUT:
        rng = np.random.RandomState(calibration["prediction_seed"])
        scores = np.clip(arrays[f"adb_{part}_scores"].astype(float), .001, .999)
        for group in (0, 1):
            indices = np.flatnonzero(arrays[f"{part}_a"] == group)
            mixed = rng.random(len(indices)) <= float(rates["mix_rates"][str(group)])
            scores[indices[mixed]] = float(rates["base_rates"][str(group)])
        _require(np.array_equal(scores, arrays[f"{name}_{part}_scores"]) and
                 np.array_equal(scores >= .5, arrays[f"{name}_{part}_labels"]),
                 f"{name} {part} scores or labels differ from group-wise seeded replay")


def describe_german_outputs(metadata, arrays):
    """Resolve every requested stage to its actual raw arrays and replay the corrected validation guard."""
    roles = _check_stage_identities(metadata, arrays)
    family, stages = metadata["family"], metadata["stages"]
    descriptions, validation = {}, {}
    keys = {f"{part}_{field}" for part in PARTITIONS for field in ("a", "y", "legacy_y", "source_label", "ordinals")}
    if "reweighing_weights" in arrays:
        keys.add("reweighing_weights")
    for name in HISTORICAL:
        stage = stages[name]
        status, fits = stage["status"], stage["predictor_fit_attempts"]
        _require(status in ("success", "failed", "blocked") and type(fits) is int and fits in (0, 1) and
                 (fits == 0 or (status != "blocked" and name in ("baseline", "reweighing", "adb"))),
                 f"Invalid {name} predictor attempts or status")
        row = {"requested_stage": name, "run_id": stage["run_id"], "status": status, "predictor_fit_attempts": fits,
               "realized_method": None, "source_stage": None, "source_run_id": None, "source_artifact_id": None,
               "predictions": {}}
        descriptions[name] = row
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
            _require(error.get("type") and isinstance(error.get("message"), str), f"Missing {name} failure record")
            row["error"] = dict(error)
        if status == "blocked":
            _require(isinstance(stage.get("reason"), str) and stage["reason"], f"Missing {name} blocking reason")
            row["reason"] = stage["reason"]
        if status != "success" or name == "historical_guard":
            _require("output_sha256" not in stage, f"Unexpected {name} output hashes")
            continue
        refs = _predictions(name, stage, arrays)
        keys.update(stage["output_sha256"])
        artifact = canonical_hash({"run_id": stage["run_id"], "output_sha256": stage["output_sha256"]})
        row.update(source_stage=name, source_run_id=stage["run_id"], source_artifact_id=artifact, predictions=refs)
        if name in ("baseline", "reweighing"):
            row["realized_method"], row["majority_fallback"] = _family_method(name, family, stage, arrays)
        elif name == "adb":
            _require(fits == 1, "A successful ADB needs a predictor fit")
            row["realized_method"] = "ADB"
        else:
            _replay_candidate(name, row["calibration"], arrays)
            row["realized_method"] = "ADB+CEO-" + name.removeprefix("ceo_")
        if name in (*CANDIDATES, "reweighing"):
            validation[name] = {"validation": evaluate_predictions(arrays["validation_y"],
                                                                    arrays[f"{name}_validation_labels"], arrays["validation_a"])}
    _require(set(arrays) == keys and metadata["predictor_fit_attempts"] == sum(r["predictor_fit_attempts"]
                                                                                for r in descriptions.values()),
             "Output arrays or total fit attempts differ")
    _verify_guard(stages, validation, arrays)
    guard, row = stages["historical_guard"], descriptions["historical_guard"]
    chosen = guard["selected_stage"]
    row["selection"] = {"partition": "validation", "selected_stage": chosen, "selected_run_id": guard["selected_run_id"],
                        "triggers": list(guard["triggers"])}
    if chosen is not None:
        counts = {str(g): int(np.count_nonzero(arrays["validation_a"] == g)) for g in (0, 1)}
        minimum = min(counts.values())
        diagnostics = guard["diagnostics"]
        _require(diagnostics["validation"]["group_counts"] == counts and
                 diagnostics["support_gate"]["value"] == minimum and diagnostics["support_gate"]["passed"] == (minimum >= 50),
                 "Guard support differs from the corrected validation groups")
        for field in ("realized_method", "source_stage", "source_run_id", "source_artifact_id", "predictions"):
            row[field] = descriptions[chosen][field]
    return descriptions


def verify_german_outputs(metadata, arrays, previous_separated, canonical_data):
    """Authenticate saved inputs from an independently rebuilt preparation and evaluate on source age > 25."""
    from scripts.legacy_german_group import ADAPTER_SOURCES, apply_german_group

    expected = apply_german_group(previous_separated, canonical_data)
    _require(metadata["preparation"] == expected.metadata and expected.metadata["rung"] == RUNG,
             "Saved preparation differs from the German correction on the preceding rows")
    sources = {path: sha(ROOT / path) for path in ADAPTER_SOURCES}
    runtime = {"rung": RUNG, "sources": sources, "reference": capture_provenance(),
               "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")}
    _require(metadata["source_files_sha256"] == sources and metadata["implementation_id"] == canonical_hash(runtime),
             "Different German group adapter or runtime")
    ages = np.asarray(canonical_data.metadata["source_ages"])
    for name, old in previous_separated.parts.items():
        correct = (ages[old.rows] > 25).astype(old.a.dtype)
        vectors = {"ordinals": old.rows, "y": old.y, "a": correct, "legacy_y": previous_separated.legacy_labels[name],
                   "source_label": previous_separated.source_labels[name]}
        for field, value in vectors.items():
            key = f"{name}_{field}"
            _require(key in arrays and _array_hash(arrays[key]) == _array_hash(value),
                     f"Saved {key} differs from the source-aligned German partition")
    rows = describe_german_outputs(metadata, arrays)
    _require(metadata["truthful_outputs"] == rows, "Saved output descriptions differ from replay")
    metrics = {name: {p: evaluate_predictions(arrays[f"{p}_y"], arrays[f"{name}_{p}_labels"], arrays[f"{p}_a"],
                                              arrays[f"{name}_{p}_scores"], score_semantics="outcome_probability")
                      for p in HELD_OUT} for name, row in rows.items() if row["source_stage"] == name}
    return metrics, {"rung": RUNG, "partition_id": expected.metadata["partition_id"],
                     "adb_boundary_id": expected.metadata["adb_boundary_id"], "rng_seeds": expected.metadata["rng_seeds"],
                     "status_counts": dict(Counter(row["status"] for row in rows.values())),
                     "predictor_fit_attempts": metadata["predictor_fit_attempts"], "raw_prediction_stages": len(metrics)}
