"""Full-precision binary metrics for the controlled FairLens protocol.

The favorable outcome is 1, the reference group is 1, and every signed
between-group gap is group 0 minus group 1. Undefined metrics are records
with ``value=None``, ``valid_count=0`` and a reason, never NaN or an epsilon.
``valid_count`` counts this evaluation's one metric estimate, not observations;
observation denominators live in each block's ``counts``.

AUROC and average precision use supplied scores only. Their scikit-learn 1.8
definitions are documented at:
https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.roc_auc_score.html
https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.average_precision_score.html
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


SCORE_SEMANTICS = frozenset(
    {"outcome_probability", "decision_probability", "ranking_score"}
)


def _metric(value: float | None, reason: str | None = None) -> dict[str, Any]:
    if value is None:
        if not reason:
            raise ValueError("Undefined metrics require a reason")
        return {"value": None, "valid_count": 0, "reason": reason}
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("Metric computation produced a non-finite value")
    return {"value": result, "valid_count": 1, "reason": None}


def _ratio(numerator: int, denominator: int, reason: str) -> dict[str, Any]:
    return _metric(numerator / denominator) if denominator else _metric(None, reason)


def _binary_array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if array.dtype.kind not in "biuf" or not np.all(np.isin(array, [0, 1])):
        raise ValueError(f"{name} must contain only numeric binary values 0 and 1")
    return array.astype(np.int8, copy=False)


def _block(
    truth: np.ndarray,
    predicted: np.ndarray,
    scores: np.ndarray | None,
    score_semantics: str | None,
) -> dict[str, Any]:
    n = int(truth.size)
    tp = int(np.count_nonzero((truth == 1) & (predicted == 1)))
    tn = int(np.count_nonzero((truth == 0) & (predicted == 0)))
    fp = int(np.count_nonzero((truth == 0) & (predicted == 1)))
    fn = int(np.count_nonzero((truth == 1) & (predicted == 0)))
    positive, negative = tp + fn, tn + fp
    selected, rejected = tp + fp, tn + fn
    counts = {
        "n": n,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "actual_favorable": positive,
        "actual_adverse": negative,
        "predicted_favorable": selected,
        "predicted_adverse": rejected,
    }
    tpr = _ratio(tp, positive, "No actual favorable outcomes")
    fpr = _ratio(fp, negative, "No actual adverse outcomes")
    specificity = _ratio(tn, negative, "No actual adverse outcomes")
    rates = {
        "selection_rate": _ratio(selected, n, "No observations"),
        "favorable_prevalence": _ratio(positive, n, "No observations"),
        "true_positive_rate": tpr,
        "false_positive_rate": fpr,
    }
    metrics = {
        "accuracy": _ratio(tp + tn, n, "No observations"),
        "balanced_accuracy": (
            _metric((tp / positive + tn / negative) / 2)
            if positive and negative
            else _metric(None, "Balanced accuracy requires both actual outcome classes")
        ),
        "precision": _ratio(tp, selected, "No predicted favorable outcomes"),
        "recall": tpr.copy(),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn, "No actual or predicted favorable outcomes"),
        "specificity": specificity,
        "adverse_precision": _ratio(tn, rejected, "No predicted adverse outcomes"),
        "adverse_recall": specificity.copy(),
    }
    if scores is None:
        metrics["auroc"] = _metric(None, "No scores supplied; hard predictions are not substituted")
        metrics["average_precision"] = _metric(
            None, "No scores supplied; hard predictions are not substituted"
        )
    else:
        metrics["auroc"] = (
            _metric(roc_auc_score(truth, scores))
            if positive and negative
            else _metric(None, "AUROC requires both actual outcome classes")
        )
        metrics["average_precision"] = (
            _metric(average_precision_score(truth, scores))
            if positive
            else _metric(None, "Average precision requires actual favorable outcomes")
        )
    metrics["brier_score"] = (
        _metric(np.mean((scores - truth) ** 2))
        if n and scores is not None and score_semantics == "outcome_probability"
        else _metric(
            None,
            "No observations" if not n else "Brier score requires supplied outcome probabilities",
        )
    )
    return {"counts": counts, "rates": rates, "metrics": metrics}


def _difference(
    left: dict[str, Any], right: dict[str, Any], component: str
) -> dict[str, Any]:
    if left["value"] is None or right["value"] is None:
        missing = []
        if left["value"] is None:
            missing.append(f"group 0: {left['reason']}")
        if right["value"] is None:
            missing.append(f"group 1: {right['reason']}")
        return _metric(None, f"Undefined {component}; " + "; ".join(missing))
    return _metric(left["value"] - right["value"])


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    groups: Any,
    scores: Any | None = None,
    *,
    score_semantics: str | None = None,
    near_constant_threshold: float = 0.02,
) -> dict[str, Any]:
    """Evaluate aligned observations without rounding or silently dropping rows.

    Inputs must be nonempty, equally sized, one-dimensional numeric arrays.
    ``y_true``, ``y_pred`` and ``groups`` are binary. A caller supplying scores
    must declare their meaning: favorable-outcome probabilities, positive-
    decision probabilities, or larger-is-more-favorable ranking scores. This
    declaration does not establish calibration. Probability inputs must lie
    in [0, 1]. The caller remains responsible for the samples' alignment and
    the adapter's verified score semantics.

    Near-constant predictions have a minority predicted-class proportion at
    below the supplied threshold (default 0.02). The boundary is strict to
    match the approved guard's inclusive acceptance range [0.02, 0.98].
    Exactly constant predictions also have a separate flag.
    Low utility means accuracy below the observed majority-class rate; it is
    independent of the two constancy flags and does not remove observations.

    The returned dictionary serializes with ``json.dumps(..., allow_nan=False)``.
    """
    truth = _binary_array(y_true, "y_true")
    predicted = _binary_array(y_pred, "y_pred")
    group = _binary_array(groups, "groups")
    if not truth.size:
        raise ValueError("Evaluation requires at least one observation")
    if not (truth.size == predicted.size == group.size):
        raise ValueError("y_true, y_pred and groups must have equal lengths")
    if not isinstance(near_constant_threshold, (int, float, np.integer, np.floating)):
        raise ValueError("near_constant_threshold must be numeric")
    threshold = float(near_constant_threshold)
    if not np.isfinite(threshold) or not 0 <= threshold < 0.5:
        raise ValueError("near_constant_threshold must lie in [0, 0.5)")

    score_array = None
    if scores is None:
        if score_semantics is not None:
            raise ValueError("score_semantics must be None when no scores are supplied")
    else:
        if score_semantics not in SCORE_SEMANTICS:
            raise ValueError(f"Supplied scores require score_semantics in {sorted(SCORE_SEMANTICS)}")
        score_array = np.asarray(scores)
        if score_array.ndim != 1 or score_array.size != truth.size:
            raise ValueError("scores must be one-dimensional and aligned with y_true")
        if score_array.dtype.kind not in "biuf" or not np.all(np.isfinite(score_array)):
            raise ValueError("scores must contain only finite numeric values")
        score_array = score_array.astype(float, copy=False)
        if score_semantics != "ranking_score" and np.any((score_array < 0) | (score_array > 1)):
            raise ValueError("Probability scores must lie in [0, 1]")

    overall = _block(truth, predicted, score_array, score_semantics)
    by_group = {}
    for value in (0, 1):
        mask = group == value
        by_group[str(value)] = _block(
            truth[mask], predicted[mask],
            None if score_array is None else score_array[mask], score_semantics,
        )
    rates_0, rates_1 = by_group["0"]["rates"], by_group["1"]["rates"]
    spd = _difference(rates_0["selection_rate"], rates_1["selection_rate"], "selection rate")
    tpr_gap = _difference(rates_0["true_positive_rate"], rates_1["true_positive_rate"], "TPR")
    fpr_gap = _difference(rates_0["false_positive_rate"], rates_1["false_positive_rate"], "FPR")
    selection_0, selection_1 = rates_0["selection_rate"]["value"], rates_1["selection_rate"]["value"]
    if selection_0 is None or selection_1 is None:
        di = _metric(None, "DI requires observations in both groups")
    elif selection_1 == 0:
        di = _metric(
            None,
            "DI is undefined (0/0): both group selection rates are zero"
            if selection_0 == 0
            else "DI is infinite: the reference-group selection rate is zero",
        )
    else:
        di = _metric(selection_0 / selection_1)
    if tpr_gap["value"] is None or fpr_gap["value"] is None:
        aod = _metric(None, "AOD requires defined TPR and FPR in both groups")
        eo_gap = _metric(None, "Equalized-odds gap requires defined TPR and FPR in both groups")
    else:
        aod = _metric((tpr_gap["value"] + fpr_gap["value"]) / 2)
        eo_gap = _metric(max(abs(tpr_gap["value"]), abs(fpr_gap["value"])))

    n = overall["counts"]["n"]
    majority_rate = max(overall["counts"]["actual_favorable"], overall["counts"]["actual_adverse"]) / n
    minority_prediction_fraction = min(
        overall["counts"]["predicted_favorable"], overall["counts"]["predicted_adverse"]
    ) / n
    return {
        "schema_version": 1,
        "favorable_label": 1,
        "reference_group": 1,
        "gap_direction": "group_0_minus_group_1",
        "auprc_convention": "average_precision",
        "score_semantics": score_semantics,
        "score_calibration_assumed": False,
        "overall": overall,
        "by_group": by_group,
        "fairness": {
            "spd": spd,
            "di": di,
            "aod": aod,
            "eod": tpr_gap.copy(),
            "tpr_gap": tpr_gap,
            "fpr_gap": fpr_gap,
            "equalized_odds_gap": eo_gap,
        },
        "diagnostics": {
            "majority_class_accuracy": majority_rate,
            "low_utility": overall["metrics"]["accuracy"]["value"] < majority_rate,
            "constant_predictions": minority_prediction_fraction == 0,
            "near_constant_predictions": minority_prediction_fraction < threshold,
            "minority_prediction_fraction": minority_prediction_fraction,
            "near_constant_threshold": threshold,
        },
    }
