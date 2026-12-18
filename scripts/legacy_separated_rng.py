"""Track L's separated RNG rung, retaining the original ordered partitions and model recipes."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from time import perf_counter

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.policies import choose_legacy_adaptive
from scripts import legacy_compatibility as legacy
from scripts import legacy_single_protected as single
from scripts.legacy_rung_protocol import ceo_candidate_identity, resolve_rung
from scripts.run_measured_pilot import ROOT, sha


RUNG = "separated_rng"
ADAPTER_SOURCES = (*single.ADAPTER_SOURCES, "scripts/legacy_separated_rng.py", "scripts/legacy_rng_audit.py")
SEED_ROLES = ("split_seed", "training_seed", "adb_training_seed", "prediction_seed")


@dataclass
class PreparedSeparated(single.PreparedSingle):
    """Preserve prior matrices, labels and ADB boundary while binding independent RNG roles."""


def _checked_worker(prepared):
    if canonical_hash(prepared.metadata) != prepared.prepared_id:
        raise ValueError("Prepared RNG inputs differ from their original identity")
    single.training._verify_prepared(prepared)
    worker, boundary = single._worker_inputs(prepared)
    meta = prepared.metadata
    if (boundary != meta["adb_boundary"] or canonical_hash(boundary) != meta["adb_boundary_id"]
            or boundary["estimator_feature_names"] != meta["adb_feature_names"]):
        raise ValueError("Single-protected ADB boundary differs from the recorded inputs")
    return worker


def apply_separated_rng(previous_single_prepared):
    """Bind the new seed roles to an authenticated predecessor; never split or refit here."""
    old = previous_single_prepared
    if not isinstance(old, single.PreparedSingle) or old.metadata.get("rung") != single.RUNG:
        raise ValueError("Expected the single-protected predecessor")
    _checked_worker(old)
    # Effective training and prediction seeds agree for all four families on
    # this rung. The concrete family is resolved again at the fit entry point.
    seed = old.metadata["legacy_seed"]
    resolved = resolve_rung(old.metadata["dataset"], "RF", seed, RUNG)
    meta = {**old.metadata, "rung": RUNG, "single_preparation_id": old.prepared_id,
            "rng_seeds": {k: resolved[k] for k in SEED_ROLES}}
    return PreparedSeparated(old.parts, meta, old.adb_script, old.legacy_labels, old.source_labels, canonical_hash(meta))


def prepare_separated_rng(archive_path, dataset, legacy_seed):
    old = single.prepare_single_protected(archive_path, dataset, legacy_seed)
    protocol = json.loads(single.training.favorable.RUNG_PROTOCOL.read_bytes())
    expected = {"partition_id": old.metadata["partition_id"], "split_seed": legacy_seed, "split_manifest_id": None}
    if protocol["bindings"][f"{dataset}/{legacy_seed}"][RUNG] != expected:
        raise ValueError("The separated RNG rung must retain its verified historical partitions")
    return apply_separated_rng(old)


@dataclass(frozen=True)
class _OperationInputs:
    """Adapt explicit per-operation seeds to the legacy helper API without altering scientific metadata."""
    parts: dict
    metadata: dict
    adb_script: bytes


def _legacy_inputs(prepared, seed):
    # Only the old operation helpers see this dictionary. Their 'legacy_seed'
    # parameter controls the estimator constructor, worker payload or CEO RNG.
    meta = {"legacy_seed": seed, "protected_attribute": prepared.metadata["protected_attribute"],
            "target_column": prepared.metadata["target_column"]}
    return _OperationInputs(prepared.parts, meta, prepared.adb_script)


def _family_predictions(prepared, family, weights, seed, stage):
    if family != "TabNet":
        rows = np.arange(len(prepared.parts["train"].rows))
        return legacy._baseline(_legacy_inputs(prepared, seed), family, rows, weights, stage)
    # The historical TabNet helper hard-codes 42. Apply the same recipe with
    # the independently resolved training seed at its actual constructor.
    from pytorch_tabnet.tab_model import TabNetClassifier
    from torch.optim import Adam
    train = prepared.parts["train"]
    estimator = TabNetClassifier(seed=seed, verbose=0, n_d=16, n_a=16, n_steps=3,
                                 optimizer_fn=Adam, optimizer_params={"lr": 2e-2})
    classes = np.unique(train.y)
    if len(classes) == 1:
        stage["majority_fallback"] = {"reason": "single training class"}
        return {k: (np.full(len(prepared.parts[k].rows), classes[0]), np.full(len(prepared.parts[k].rows), .5))
                for k in ("test", "validation")}
    stage["predictor_fit_attempts"] += 1
    estimator.fit(train.x.astype(np.float32), train.y, weights=0 if weights is None else weights,
                  max_epochs=50, patience=10, batch_size=1024, virtual_batch_size=128)
    outputs = {}
    for k in ("test", "validation"):
        x = prepared.parts[k].x.astype(np.float32)
        labels, probabilities = estimator.predict(x), estimator.predict_proba(x)
        outputs[k] = (labels, probabilities[:, 0 if probabilities.shape[1] == 1 else 1])
    return outputs


def _weights(prepared):
    from aif360.algorithms.preprocessing import Reweighing
    train = prepared.parts["train"]
    transformer = Reweighing(**legacy._group_options(prepared))
    return transformer.fit_transform(legacy._binary_dataset(prepared, train.a, train.y)).instance_weights


def _run_guard(stages, arrays, common, prepared):
    start = perf_counter()
    unavailable = [name for name in ("baseline", "reweighing", "adb") if stages[name]["status"] != "success"]
    if unavailable:
        source_ids = {name: stage["run_id"] for name, stage in stages.items()}
        outcome = {"status": "blocked", "reason": "An upstream predictor did not complete the historical family pipeline",
                   "selected_stage": None, "selected_run_id": None, "unavailable_stages": unavailable,
                   "triggers": ["upstream_predictor_unavailable"]}
    else:
        candidates = {cost: legacy._validation_result("ceo_" + cost, stages, arrays, prepared)
                      for cost in legacy.CONSTRAINTS}
        fallback = legacy._validation_result("reweighing", stages, arrays, prepared)
        decision = choose_legacy_adaptive(candidates, fallback)
        selected, = (name for name, stage in stages.items() if stage["run_id"] == decision.selected_run_id)
        source_ids = decision.diagnostics["source_run_ids"]
        outcome = {"status": decision.status, "selected_stage": selected, "selected_run_id": decision.selected_run_id,
                   "diagnostics": decision.diagnostics, "triggers": decision.diagnostics["triggers"]}
    identity = {**common, "method": "historical_guard", "source_run_ids": source_ids}
    stages["historical_guard"] = {**outcome, "identity": identity, "run_id": canonical_hash(identity),
                                  "predictor_fit_attempts": 0, "elapsed_seconds": perf_counter() - start}


def run_separated_rng(prepared, family):
    """Fit one family cell with separate split, model and randomized prediction seeds."""
    from scripts.legacy_rng_audit import describe_rng_outputs
    if not isinstance(prepared, PreparedSeparated) or prepared.metadata.get("rung") != RUNG:
        raise ValueError("Expected prepared separated RNG inputs")
    worker = _checked_worker(prepared)
    prep = prepared.metadata
    dataset, seed = prep["dataset"], prep["legacy_seed"]
    config = resolve_rung(dataset, family, seed, RUNG)
    if prep["rng_seeds"] != {k: config[k] for k in SEED_ROLES}:
        raise ValueError("Effective RNG seeds differ from the prepared role assignments")
    fit_seed, adb_seed, decision_seed = (config[k] for k in ("training_seed", "adb_training_seed", "prediction_seed"))
    bindings = {f: sha(ROOT / f) for f in ADAPTER_SOURCES}
    implementation = canonical_hash({"rung": RUNG, "sources": bindings, "reference": capture_provenance(),
                                     "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")})
    common = {"dataset": dataset, "family": family, "legacy_seed": seed, "rung": RUNG,
              "implementation_id": implementation, "preparation_id": prepared.prepared_id}
    stages, arrays = {}, {}
    for name, part in prepared.parts.items():
        arrays.update({f"{name}_ordinals": part.rows, f"{name}_y": part.y, f"{name}_a": part.a,
                       f"{name}_legacy_y": prepared.legacy_labels[name], f"{name}_source_label": prepared.source_labels[name]})
    baseline = {**common, "method": "baseline", "training_seed": fit_seed}
    legacy._run_stage("baseline", baseline, stages, arrays, prepared,
                      lambda s: _family_predictions(prepared, family, None, fit_seed, s))
    start = perf_counter()
    weight_error = None
    try:
        weights = _weights(prepared)
        arrays["reweighing_weights"] = weights
        weight_id = legacy._array_hash(weights)
    except Exception as exc:
        weights, weight_id = None, None
        weight_error = f"Reweighing transform failed: {type(exc).__name__}: {exc}"
    transform_seconds = perf_counter() - start
    reweighing = {**common, "method": "reweighing", "weight_sha256": weight_id, "training_seed": fit_seed}
    legacy._run_stage("reweighing", reweighing, stages, arrays, prepared,
                      lambda s: _family_predictions(prepared, family, weights, fit_seed, s), blocked=weight_error)
    stages["reweighing"]["weight_transform_seconds"] = transform_seconds
    large = len(prepared.parts["train"].rows) > 30000
    adb = {**common, "method": "adb", "training_seed": adb_seed, "weight_sha256": weight_id,
           "archived_subprocess_sha256": prep["adb_subprocess_sha256"], "hidden_units": 200,
           "num_epochs": 150 if large else 50, "batch_size": 512 if large else 256}
    legacy._run_stage("adb", adb, stages, arrays, prepared,
                      lambda s: legacy._adversary(_legacy_inputs(worker, adb_seed), family, weights, s), blocked=weight_error)
    actual_parent = canonical_hash({"run_id": stages["adb"]["run_id"], "output_sha256": stages["adb"].get("output_sha256")})
    stages["adb"]["parent_artifact_id"] = actual_parent
    for cost in legacy.CONSTRAINTS:
        candidate = ceo_candidate_identity(parent_id=actual_parent, partition_id=prep["partition_id"],
                                           implementation_id=implementation, cost_constraint=cost, prediction_seed=decision_seed)
        identity = {k: v for k, v in candidate.items() if k != "candidate_id"}
        legacy._run_stage("ceo_" + cost, identity, stages, arrays, prepared,
                          lambda s: legacy._ceo(_legacy_inputs(prepared, decision_seed), arrays, cost, s),
                          blocked=None if stages["adb"]["status"] == "success" else "ADB parent unavailable")
    _run_guard(stages, arrays, common, prepared)
    metadata = {"dataset": dataset, "legacy_seed": seed, "family": family, "rung": RUNG, "branch": RUNG,
                "model_seed": fit_seed, "seed_roles": config, "preparation": prep, "source_files_sha256": bindings,
                "implementation_id": implementation, "stages": stages,
                "predictor_fit_attempts": sum(s["predictor_fit_attempts"] for s in stages.values())}
    metadata["truthful_outputs"] = describe_rng_outputs(metadata, arrays)
    return metadata, arrays
