"""Recover only the interrupted Taiwan joint-split ADB and its four dependents."""
from copy import deepcopy

from research.artifacts import canonical_hash
from scripts import legacy_compatibility as legacy
from scripts import legacy_joint_split_pipeline as joint
from scripts import legacy_separated_rng as rng
from scripts.legacy_accounting import require
from scripts.legacy_joint_split import PreparedJointSplit
from scripts.legacy_pilot_audit import CANDIDATES, HISTORICAL


# Taiwan, LightGBM, joint split, legacy seed 45. This is the registered
# request ID. The caller binds the actual failed attempt and retry evidence.
BINDING_ID = "ba8ed55125c60759678ba61126e1bb9fa9025bb902ff60e5605583cc3631afc2"
REUSED = ("baseline", "reweighing")


def require_interruption(task, original_meta):
    """Reject any other request, successful ADB, model error or partial match."""
    require(task["binding_id"] == BINDING_ID == canonical_hash({k: v for k, v in task.items() if k != "binding_id"})
            and all(task[k] == original_meta[k] for k in ("rung", "dataset", "family", "legacy_seed"))
            and original_meta["branch"] == joint.RUNG
            and original_meta["preparation"]["partition_id"] == task["partition_id"],
            "Recovery requires the registered Taiwan LightGBM joint split at seed 45")
    stages = original_meta["stages"]
    require(set(stages) == set(HISTORICAL) and all(stages[k]["status"] == "success" and
            "majority_fallback" not in stages[k] for k in REUSED), "Both original family fits must have succeeded")
    adb = stages["adb"]
    error = adb.get("error", {})
    require(adb["status"] == "failed" and adb["predictor_fit_attempts"] == 1
            and error.get("type") == "NotADirectoryError" and error.get("message", "").startswith("[WinError 267]")
            and "worker.log" in error["message"], "Expected the recorded ADB worker.log interruption")
    require(all(stages[k]["status"] == "blocked" for k in (*CANDIDATES, "historical_guard"))
            and stages["historical_guard"]["unavailable_stages"] == ["adb"],
            "Only the three blocked candidates and their blocked guard are recoverable")


def retry_adb(task, prepared, original_meta, original_arrays):
    """Return a joint-split payload after a single ADB launch, retaining both original fit records.

    The caller authenticates the previous attempt and checks the new payload.
    The combined fit count includes both reused stages. Only the ADB stage
    contributes a new predictor attempt to the retry ledger.
    """
    require_interruption(task, original_meta)
    require(isinstance(prepared, PreparedJointSplit)
            and prepared.prepared_id == canonical_hash(original_meta["preparation"]),
            "Recovery preparation differs from the original joint split")
    require(joint.describe_joint_outputs(original_meta, original_arrays) == original_meta["truthful_outputs"],
            "Original output lineage differs")
    worker = rng._checked_worker(prepared)
    meta = deepcopy(original_meta)
    stages = meta["stages"] = {name: meta["stages"][name] for name in REUSED}
    arrays = {name: a.copy() for name, a in original_arrays.items()}
    weights = arrays["reweighing_weights"]
    common, predictors = joint._identities(meta, legacy._array_hash(weights))
    seeds = task["seed_roles"]
    adb_input = rng._legacy_inputs(worker, seeds["adb_training_seed"])
    legacy._run_stage("adb", predictors["adb"], stages, arrays, prepared,
                      lambda stage: legacy._adversary(adb_input, task["family"], weights, stage))
    adb = stages["adb"]
    parent = canonical_hash({"run_id": adb["run_id"], "output_sha256": adb.get("output_sha256")})
    adb["parent_artifact_id"] = parent
    prediction_input = rng._legacy_inputs(prepared, seeds["prediction_seed"])
    for cost, candidate in joint._candidates(meta, parent):
        legacy._run_stage(f"ceo_{cost}", candidate, stages, arrays, prepared,
                          lambda stage: legacy._ceo(prediction_input, arrays, cost, stage),
                          blocked=None if adb["status"] == "success" else "ADB parent unavailable")
    rng._run_guard(stages, arrays, common, prepared)
    meta["predictor_fit_attempts"] = sum(s["predictor_fit_attempts"] for s in stages.values())
    meta["truthful_outputs"] = joint.describe_joint_outputs(meta, arrays)
    return meta, arrays
