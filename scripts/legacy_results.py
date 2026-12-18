"""Reconstruct T2 metrics and output lineage from an authenticated adapter payload."""
from research.artifacts import canonical_hash
from research.evaluation import evaluate_predictions
from scripts.legacy_dispatch import audit_inputs
from scripts.legacy_pilot_audit import CANDIDATES, HISTORICAL
from scripts.legacy_stage_audit import audit_stages


def _method(name, stage, family):
    if "majority_fallback" in stage:
        return "training_majority"
    if name == "reweighing":
        return "RW-" + family
    if name in CANDIDATES:
        return "ADB+CEO-" + name.removeprefix("ceo_")
    return "ADB" if name == "adb" else family


def _failures(name, stage, outputs):
    """Keep the common transform failure distinct from its two dependent predictors."""
    if stage["status"] == "failed":
        return [stage["run_id"]]
    if stage["status"] != "blocked":
        return []
    if name in ("reweighing", "adb"):
        identity = stage["identity"]
        return [canonical_hash({"transform": "reweighing", "family": identity["family"],
                                "preparation_id": identity["preparation_id"],
                                "implementation_id": identity["implementation_id"], "reason": stage["reason"]})]
    parents = ["adb"] if name in CANDIDATES else stage["unavailable_stages"]
    return sorted({failure for parent in parents for failure in outputs[parent]["failure_ids"]})


def analyze(task, prepared, meta, arrays, *, provenance_id=None):
    """Audit before evaluating. Guard decisions point to an existing raw metric record."""
    audit_inputs(task, prepared, meta, arrays, provenance_id=provenance_id)
    audit_stages(task, prepared, meta, arrays)
    metrics, outputs = {}, {}
    names = ("d18_baseline",) if task["rung"] == "d18" else HISTORICAL
    adverse = task["rung"] == "historical" and task["dataset"] != "adult"
    for name in names:
        stage = meta["stages"][name]
        row = {"run_id": stage["run_id"], "status": stage["status"],
               "positive_outcome": "adverse" if adverse else "favorable",
               "predictor_fit_attempts": stage["predictor_fit_attempts"],
               "failure_ids": _failures(name, stage, outputs), "source_stage": None,
               "source_run_id": None, "source_artifact_id": None, "realized_method": None}
        outputs[name] = row
        if name in CANDIDATES:
            row["adb_parent_id"] = stage["identity"]["parent_id"]
        if stage["status"] != "success":
            continue
        if name == "historical_guard":
            selected = outputs[stage["selected_stage"]]
            for key in ("source_stage", "source_run_id", "source_artifact_id", "realized_method"):
                row[key] = selected[key]
            continue
        artifact = canonical_hash({"run_id": stage["run_id"], "output_sha256": stage["output_sha256"]})
        row.update(source_stage=name, source_run_id=stage["run_id"], source_artifact_id=artifact,
                   realized_method=_method(name, stage, task["family"]))
        metrics[name] = {
            part: evaluate_predictions(arrays[f"{part}_y"], arrays[f"{name}_{part}_labels"],
                                       arrays[f"{part}_a"], arrays[f"{name}_{part}_scores"],
                                       score_semantics="outcome_probability")
            for part in ("validation", "test")}
    return metrics, outputs
