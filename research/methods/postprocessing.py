"""Validation-fitted postprocessors tied to their actual, already fitted parent.

CEO uses AIF360 0.6.1's stochastic score transformation. ThresholdOptimizer
uses Fairlearn 0.14.0's public sampled prediction and its inspected, version-
pinned probability-mass adapter. Neither path fits or clones the parent.
"""

from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import inspect

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from research.methods.aif_bridge import GROUP, make_binary_dataset
from research.methods.base import PredictionOutput, check_seed


class PostprocessingFitError(ValueError):
    """An algorithm failed its numerical validity gate; diagnostics are retained."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


@contextmanager
def _preserve_numpy_rng():
    # AIF360 CEO.predict calls np.random.seed. The runner is sequential; this
    # prevents its prediction seed from changing later fits or caller draws.
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def _version_gate(package, required):
    installed = version(package)
    if installed != required:
        raise RuntimeError(f"This verified adapter requires {package}=={required}; found {installed}")
    return installed


def _source_hash(cls):
    from pathlib import Path

    return hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()


def _matrix_and_groups(X, groups, feature_names):
    matrix = np.asarray(X, dtype=float)
    group = np.asarray(groups)
    names = tuple(feature_names)
    if matrix.ndim != 2 or not len(matrix) or matrix.shape[1] != len(names):
        raise ValueError("Nonempty prediction matrix and feature names must align")
    if len(set(names)) != len(names) or not all(isinstance(name, str) for name in names):
        raise ValueError("Feature names must be unique strings")
    if not np.isfinite(matrix).all():
        raise ValueError("Postprocessor predictors must be finite")
    if group.shape != (len(matrix),) or not np.isin(group, [0, 1]).all():
        raise ValueError("Postprocessor groups must be aligned binary values")
    return matrix, group.astype(int), names


def _probabilities(values, count, description):
    values = np.asarray(values, dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"{description} must be aligned finite values")
    if ((values < 0) | (values > 1)).any():
        raise ValueError(f"{description} outside [0, 1]; values are not clipped")
    return values.copy()


class _FrozenScoreEstimator(ClassifierMixin, BaseEstimator):
    """A fitted score-only estimator: features are frozen parent probabilities."""

    def __init__(self):
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = 1
        self.fitted_ = True

    def fit(self, X, y=None, **kwargs):
        raise RuntimeError("Frozen parent scores must never be refitted")

    def predict_proba(self, X):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != 1:
            raise ValueError("Frozen score estimator expects exactly one score column")
        positive = _probabilities(values[:, 0], len(values), "Frozen parent scores")
        return np.column_stack([1 - positive, positive])


def _parent_output(parent, X, groups, seed):
    output = parent.predict(X, groups, prediction_seed=seed).validate(len(X))
    if output.score_semantics != "outcome_probability":
        raise ValueError("Core postprocessors require parent favorable-outcome probabilities")
    return output, _probabilities(output.scores, len(X), "Parent probabilities")


def _scored_validation_hash(scores, labels, groups):
    digest = hashlib.sha256()
    for array in (scores, labels, groups):
        digest.update(np.asarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def _finite_or_description(value):
    value = float(value)
    if np.isnan(value):
        return "NaN"
    if np.isposinf(value):
        return "+Infinity"
    if np.isneginf(value):
        return "-Infinity"
    return value


def _ceo_parameters(algorithm):
    return {
        "mix_rates": {"0": _finite_or_description(algorithm.unpriv_mix_rate),
                      "1": _finite_or_description(algorithm.priv_mix_rate)},
        "base_rates": {"0": _finite_or_description(algorithm.base_rate_unpriv),
                       "1": _finite_or_description(algorithm.base_rate_priv)},
    }


def _check_ceo_parameters(algorithm):
    diagnostics = _ceo_parameters(algorithm)
    values = [algorithm.unpriv_mix_rate, algorithm.priv_mix_rate,
              algorithm.base_rate_unpriv, algorithm.base_rate_priv]
    if not np.isfinite(values).all() or np.any(np.asarray(values) < 0) or np.any(np.asarray(values) > 1):
        raise PostprocessingFitError(
            "CEO fitted invalid mixing probabilities/base rates; raw failure retained without clamping",
            diagnostics,
        )
    return diagnostics


def _threshold_rules(algorithm):
    rules = {}
    for group, interpolation in algorithm.interpolated_thresholder_.interpolation_dict.items():
        rule = {}
        for key, value in interpolation.items():
            if key.startswith("operation"):
                rule[key] = {"operator": value.operator, "threshold": _finite_or_description(value.threshold)}
            else:
                rule[key] = _finite_or_description(value)
        rules[str(int(group))] = rule
    return rules


class FittedPostprocessor:
    def __init__(self, method, parent, algorithm, feature_names, parent_id,
                 validation_scores, resolved_params, diagnostics):
        self.method = method
        self.parent = parent
        self.algorithm = algorithm
        self.feature_names = tuple(feature_names)
        self.parent_id = parent_id
        self.validation_parent_scores = validation_scores.copy()
        self.validation_parent_scores.setflags(write=False)
        self.resolved_params = resolved_params
        self.diagnostics = diagnostics

    def predict(self, X, groups, prediction_seed=3000):
        seed = check_seed(prediction_seed, "prediction_seed")
        X, groups, _ = _matrix_and_groups(X, groups, self.feature_names)
        parent_output, scores = _parent_output(self.parent, X, groups, seed)
        extra = {
            "parent_id": self.parent_id,
            "parent_scores": scores.copy(),
            "parent_score_semantics": parent_output.score_semantics,
            "prediction_seed": seed,
        }
        if self.method == "CEO":
            strict = self.resolved_params["ceo_validity"] == "strict"
            if strict:
                _check_ceo_parameters(self.algorithm)
            dataset = make_binary_dataset(X, parent_output.labels, groups, self.feature_names)
            dataset.scores = scores.reshape(-1, 1).copy()
            previous_seed = self.algorithm.seed
            try:
                self.algorithm.seed = seed
                with _preserve_numpy_rng():
                    transformed = self.algorithm.predict(dataset, threshold=0.5)
            finally:
                self.algorithm.seed = previous_seed
            returned_scores = _probabilities(transformed.scores.ravel(), len(X), "CEO returned scores")
            mix = np.where(groups == 0, self.algorithm.unpriv_mix_rate, self.algorithm.priv_mix_rate)
            base_rate = np.where(groups == 0, self.algorithm.base_rate_unpriv, self.algorithm.base_rate_priv)
            extra.update({
                "score_kind": "sampled_postprocessed_outcome_score",
                "calibration_assumed": False,
            })
            if np.isfinite(mix).all() and ((mix >= 0) & (mix <= 1)).all():
                extra["decision_probabilities"] = (1 - mix) * (scores >= 0.5) + mix * (base_rate >= 0.5)
            else:
                extra["decision_probability_reason"] = "Not derived outside valid mixing domain; legacy library comparisons retained"
            output = PredictionOutput(transformed.labels.ravel().astype(int), returned_scores,
                                      "outcome_probability", extra)
        else:
            score_features = scores.reshape(-1, 1)
            pmf = np.asarray(self.algorithm._pmf_predict(score_features, sensitive_features=groups))
            if pmf.shape != (len(X), 2) or not np.isfinite(pmf).all() or not np.allclose(pmf.sum(axis=1), 1, rtol=0, atol=1e-12):
                raise ValueError("ThresholdOptimizer returned an invalid probability mass function")
            decision_probabilities = _probabilities(pmf[:, 1], len(X), "TO decision probabilities")
            if ((pmf[:, 0] < 0) | (pmf[:, 0] > 1)).any():
                raise ValueError("TO negative-decision probabilities outside [0, 1]")
            labels = self.algorithm.predict(score_features, sensitive_features=groups, random_state=seed)
            extra.update({"score_kind": "positive_decision_probability", "calibration_assumed": False})
            output = PredictionOutput(np.asarray(labels, dtype=int), decision_probabilities,
                                      "decision_probability", extra)
        return output.validate(len(X))


def fit_postprocessor(method, parent, X_val, y_val, groups_val, feature_names,
                      prediction_seed=3000, *, parent_id, cost_constraint=None, ceo_validity="strict"):
    """Fit CEO or TO only on explicitly supplied validation observations.

    The parent is used once for validation scores, never fitted or cloned.
    Sample identities and the validation/test separation remain the runner's
    responsibility. The scored validation fingerprint records what was fitted.
    """
    if method not in {"CEO", "TO"}:
        raise ValueError("method must be 'CEO' or 'TO'")
    if method == "TO" and cost_constraint is not None:
        raise ValueError("cost_constraint is a CEO-only parameter")
    if ceo_validity not in {"strict", "legacy_library_comparison"} or (method != "CEO" and ceo_validity != "strict"):
        raise ValueError("Legacy numerical behavior is an explicit CEO-only policy")
    constraint = "weighted" if cost_constraint is None else cost_constraint
    if method == "CEO" and constraint not in {"weighted", "fnr", "fpr"}:
        raise ValueError("CEO cost_constraint must be weighted, fnr or fpr")
    if not isinstance(parent_id, str) or not parent_id.strip():
        raise ValueError("An explicit nonempty parent_id is required")
    seed = check_seed(prediction_seed, "prediction_seed")
    X, groups, names = _matrix_and_groups(X_val, groups_val, feature_names)
    labels = np.asarray(y_val)
    if labels.shape != (len(X),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Validation labels must be aligned binary values")
    labels = labels.astype(int)
    if set((groups * 2 + labels).tolist()) != {0, 1, 2, 3}:
        raise ValueError("Postprocessing validation requires both outcomes in both groups")
    parent_output, scores = _parent_output(parent, X, groups, seed)
    resolved = {"method": method, "parent_id": parent_id,
                "fit_partition": "validation", "validation_prediction_seed": seed}
    diagnostics = {
        "validation_rows": len(X),
        "scored_validation_sha256": _scored_validation_hash(scores, labels, groups),
        "parent_score_semantics": parent_output.score_semantics,
        "parent_refitted": False,
        "calibration_assumed": False,
    }
    if method == "CEO":
        installed = _version_gate("aif360", "0.6.1")
        from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing

        truth = make_binary_dataset(X, labels, groups, names)
        predicted = truth.copy(deepcopy=True)
        predicted.labels = np.asarray(parent_output.labels, dtype=float).reshape(-1, 1).copy()
        predicted.scores = scores.reshape(-1, 1).copy()
        algorithm = CalibratedEqOddsPostprocessing(
            unprivileged_groups=[{GROUP: 0}], privileged_groups=[{GROUP: 1}],
            cost_constraint=constraint, seed=seed,
        )
        with _preserve_numpy_rng():
            algorithm.fit(truth, predicted)
        if ceo_validity == "strict":
            diagnostics.update(_check_ceo_parameters(algorithm))
        else:
            # Historical AIF360 prediction compares uniforms against the raw
            # mix rate, even when that rate is outside [0,1] or NaN. Preserve
            # the library behavior for this separately labelled sensitivity;
            # never alter the algorithm's rates or the strict raw-CEO path.
            diagnostics.update(_ceo_parameters(algorithm))
            try:
                _check_ceo_parameters(algorithm)
                diagnostics["legacy_invalid_parameters"] = False
            except PostprocessingFitError:
                diagnostics["legacy_invalid_parameters"] = True
            diagnostics["numerical_policy"] = "Historical library uniform comparisons; raw parameters retained unchanged"
        diagnostics["score_note"] = "Returned scores are sampled postprocessed outcome-like scores; calibration is not established"
        resolved.update({"aif360_version": installed, "cost_constraint": constraint, "threshold": 0.5,
                         "ceo_validity": ceo_validity,
                         "implementation_sha256": _source_hash(CalibratedEqOddsPostprocessing)})
    else:
        installed = _version_gate("fairlearn", "0.14.0")
        from fairlearn.postprocessing import ThresholdOptimizer
        from fairlearn.postprocessing._interpolated_thresholder import InterpolatedThresholder

        algorithm = ThresholdOptimizer(
            estimator=_FrozenScoreEstimator(), constraints="equalized_odds",
            objective="accuracy_score", grid_size=1000, prefit=True,
            predict_method="predict_proba", flip=False,
        )
        algorithm.fit(scores.reshape(-1, 1), labels, sensitive_features=groups)
        diagnostics["interpolation_rules"] = _threshold_rules(algorithm)
        diagnostics["score_note"] = "Scores are favorable-decision probabilities, not calibrated outcome probabilities"
        resolved.update({"fairlearn_version": installed, "constraints": "equalized_odds",
                         "objective": "accuracy_score", "grid_size": 1000, "prefit": True,
                         "predict_method": "predict_proba", "flip": False,
                         "probability_adapter": "ThresholdOptimizer._pmf_predict[:,1]",
                         "implementation_sha256": _source_hash(ThresholdOptimizer),
                         "probability_adapter_sha256": _source_hash(InterpolatedThresholder)})
    return FittedPostprocessor(method, parent, algorithm, names, parent_id, scores, resolved, diagnostics)
