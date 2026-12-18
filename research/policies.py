"""Pure validation-only selection over already recorded method outcomes.

The policy boundary deliberately has no test arrays. A separate orchestrator
resolves selected_run_id to held-out predictions only after this decision.
Raw candidate and fallback outcomes are never edited or relabelled here.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from research.evaluation import evaluate_predictions
from research.methods.base import PredictionOutput


def _binary(values, size, name):
    array = np.asarray(values)
    if array.shape != (size,) or array.dtype.kind not in "biuf" or not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must contain aligned numeric binary values")
    return array.astype(int, copy=True)


@dataclass(frozen=True)
class ValidationOutput:
    sample_ids: np.ndarray
    y_true: np.ndarray
    groups: np.ndarray
    labels: np.ndarray
    scores: np.ndarray
    score_semantics: str

    def __post_init__(self):
        ids = np.asarray(self.sample_ids)
        if (ids.ndim != 1 or not len(ids)
                or not all(isinstance(value, (str, np.str_)) and value for value in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Validation sample IDs must be nonempty, unique strings")
        arrays = {"sample_ids": ids.astype(str, copy=True)}
        for name in ("y_true", "groups", "labels"):
            arrays[name] = _binary(getattr(self, name), len(ids), name)
        scores = np.asarray(self.scores)
        if scores.dtype.kind not in "biuf":
            raise ValueError("Validation scores must be numeric")
        arrays["scores"] = scores.astype(float, copy=True)
        PredictionOutput(arrays["labels"], arrays["scores"], self.score_semantics).validate(len(ids))
        for name, array in arrays.items():
            array.setflags(write=False)
            object.__setattr__(self, name, array)


@dataclass(frozen=True)
class SystemResult:
    run_id: str
    status: str
    validation: ValidationOutput | None = None
    failure: Any = None

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("SystemResult requires a nonempty run_id")
        if self.status not in {"success", "failed"}:
            raise ValueError("SystemResult status must be success or failed")
        if self.validation is not None and not isinstance(self.validation, ValidationOutput):
            raise TypeError("SystemResult.validation must be ValidationOutput")
        if self.status == "success" and self.validation is None:
            raise ValueError("Successful systems require saved validation outputs")


@dataclass(frozen=True)
class PolicyDecision:
    status: str
    selected_run_id: str
    diagnostics: dict


def _aligned_successes(systems):
    reference = None
    for system in systems:
        if not isinstance(system, SystemResult):
            raise TypeError("Policy inputs must be SystemResult instances")
        if system.status != "success":
            continue
        current = system.validation
        if reference is None:
            reference = current
        else:
            for field in ("sample_ids", "y_true", "groups"):
                if not np.array_equal(getattr(reference, field), getattr(current, field)):
                    raise ValueError(f"Validation {field} alignment differs; no silent reordering is allowed")
    return reference


def _validation_context(validation):
    if validation is None:
        return {"sample_ids": None, "row_count": None, "group_counts": None,
                "reason": "No successful validation output is available"}
    return {"sample_ids": validation.sample_ids.tolist(), "row_count": len(validation.sample_ids),
            "group_counts": {str(a): int(np.sum(validation.groups == a)) for a in (0, 1)},
            "group_label_counts": {f"a{a}_y{y}": int(np.sum((validation.groups == a) & (validation.y_true == y)))
                                   for a in (0, 1) for y in (0, 1)}, "reason": None}


def _support(validation, threshold, *, enabled=True):
    value = None if validation is None else int(min(np.sum(validation.groups == a) for a in (0, 1)))
    return {"value": value, "threshold": threshold, "comparison": ">=", "enabled": enabled,
            "passed": True if not enabled else (None if value is None else value >= threshold),
            "reason": "Support gate disabled" if not enabled else ("No validation output" if value is None else None)}


def _quality(system, *, legacy=False):
    if system.status != "success":
        return {"status": "failed", "failure": system.failure, "gates": {},
                "triggers": ["candidate_failed"], "eligible": False, "spd": None, "selection_abs_spd": None}
    validation = system.validation
    metrics = evaluate_predictions(validation.y_true, validation.labels, validation.groups,
                                   validation.scores, score_semantics=validation.score_semantics)
    overall = metrics["overall"]["metrics"]
    accuracy = overall["accuracy"]["value"]
    majority = metrics["diagnostics"]["majority_class_accuracy"]
    balanced = overall["balanced_accuracy"]["value"]
    if legacy and balanced is None:
        # sklearn's legacy balanced_accuracy_score averages over observed true
        # classes only. The modern metric deliberately requires both classes.
        observed_recalls = [float(np.mean(validation.labels[validation.y_true == y] == y))
                            for y in (0, 1) if np.any(validation.y_true == y)]
        balanced = sum(observed_recalls) / len(observed_recalls)
    positive_rate = float(np.mean(validation.labels))
    tolerance = 1e-9 if legacy else 0.0
    gates = {
        "accuracy": {"value": accuracy, "threshold": majority, "tolerance": tolerance,
                     "comparison": ">= majority - tolerance", "passed": accuracy >= majority - tolerance},
        "balanced_accuracy": {"value": balanced, "threshold": .55, "comparison": ">=",
                              "passed": balanced is not None and balanced >= .55,
                              "reason": None if balanced is not None else overall["balanced_accuracy"]["reason"]},
        "prediction_positive_rate": {"value": positive_rate, "bounds": [.02, .98],
                                     "comparison": "inclusive", "passed": .02 <= positive_rate <= .98},
    }
    triggers = [name for name, gate in gates.items() if not gate["passed"]]
    spd = metrics["fairness"]["spd"]["value"]
    selection_abs_spd = None if spd is None else abs(round(spd, 4) if legacy else spd)
    if legacy and spd is None:
        triggers.append("undefined_spd")
    return {"status": "success", "gates": gates, "triggers": triggers, "eligible": not triggers,
            "spd": spd, "selection_abs_spd": selection_abs_spd,
            "first_legacy_quality_trigger": next((key for key in gates if not gates[key]["passed"]), None)
            if legacy else None,
            "balanced_accuracy_convention": "mean recall over observed true classes" if legacy else "both true classes required"}


def _decision(selected, role, diagnostics):
    diagnostics.update({"selected_role": role, "selected_run_id": selected.run_id,
                        "selected_status": selected.status, "selected_failure": selected.failure
                        if selected.status == "failed" else None})
    return PolicyDecision(selected.status, selected.run_id, diagnostics)


def choose_guard(candidate, fallback, threshold="off"):
    """Select the raw candidate or the declared fallback using validation only.

    OFF returns the candidate's status even if failed, without inspecting the
    fallback. Threshold zero disables support alone, retaining every utility
    gate. A failed fallback matters only when it is selected.
    """
    if not isinstance(candidate, SystemResult):
        raise TypeError("candidate must be SystemResult")
    if threshold == "off":
        return _decision(candidate, "candidate", {
            "policy": "guard", "threshold": "off", "source_run_ids": {"candidate": candidate.run_id},
            "fallback_consulted": False, "validation": None, "gates": {}, "triggers": [],
            "selection_rule": "Raw candidate, including its failure; all gates disabled",
        })
    if type(threshold) is not int or threshold not in {0, 25, 50, 100}:
        raise ValueError("Guard threshold must be 'off', 0, 25, 50 or 100")
    reference = _aligned_successes([candidate, fallback])
    quality = _quality(candidate)
    support = _support(reference, threshold, enabled=threshold != 0)
    triggers = quality["triggers"].copy()
    if support["passed"] is False:
        triggers.insert(0, "support")
    diagnostics = {
        "policy": "guard", "threshold": threshold,
        "source_run_ids": {"candidate": candidate.run_id, "fallback": fallback.run_id},
        "fallback_consulted": True, "validation": _validation_context(reference),
        "gates": {"support": support, **quality["gates"]}, "triggers": triggers,
        "candidate_status": candidate.status, "candidate_failure": candidate.failure,
        "selection_rule": "All enabled validation gates must pass; otherwise use declared fallback",
    }
    return _decision(fallback if triggers else candidate, "fallback" if triggers else "candidate", diagnostics)


def choose_legacy_adaptive(candidates, fallback, support_threshold=50):
    """Reproduce the original support/quality/SPD selection, not its whole run.

    Evidence: backend/fairness_engine.py _compute_metrics and Stage 4 CEO.
    The original gate skips CEO below 50 validation observations in either
    group; its quality check rejects accuracy < majority - 1e-9, then BA < .55,
    then positive rate outside [.02,.98]. It compares four-decimal rounded
    absolute SPD using strict '<' in fnr/fpr/weighted order.

    Candidate generation is separate. The original clipped parent scores to
    [.001,.999] before fitting/prediction; the orchestrator must reproduce and
    record this transform for candidates labelled as legacy. Here the selector
    only consumes their recorded validation outcomes on corrected parents.
    """
    order = ("fnr", "fpr", "weighted")
    if not isinstance(candidates, dict) or set(candidates) != set(order):
        raise ValueError("Legacy adaptive selection requires exactly fnr, fpr and weighted candidates")
    if type(support_threshold) is not int or support_threshold != 50:
        raise ValueError("The historical support threshold is fixed at 50")
    reference = _aligned_successes([candidates[name] for name in order] + [fallback])
    support = _support(reference, 50)
    evaluations = {name: _quality(candidates[name], legacy=True) for name in order}
    best_name, best_spd = None, float("inf")
    if support["passed"]:
        for name in order:
            result = evaluations[name]
            if result["eligible"] and result["selection_abs_spd"] < best_spd:
                best_name, best_spd = name, result["selection_abs_spd"]
    triggers = [] if best_name is not None else (["support"] if support["passed"] is False else ["support_undefined"]
                                                if support["passed"] is None else ["no_qualified_candidate"])
    diagnostics = {
        "policy": "legacy_adaptive_ceo", "support_threshold": 50,
        "source_run_ids": {**{name: candidates[name].run_id for name in order}, "fallback": fallback.run_id},
        "validation": _validation_context(reference), "support_gate": support,
        "candidate_evaluations": evaluations, "tie_order": list(order), "spd_round_digits": 4,
        "selected_constraint": best_name, "triggers": triggers,
        "selection_rule": "Historical quality gates, then smallest absolute rounded validation SPD; stable tie order",
        "candidate_generation_requirement": "Separate CEO fnr/fpr/weighted fits on validation; clip parent scores to [.001,.999] for legacy candidates",
    }
    return _decision(fallback if best_name is None else candidates[best_name],
                     "fallback" if best_name is None else "candidate", diagnostics)
