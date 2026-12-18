"""Fixed classical recipes, explicit weight routing, and randomized EG outputs.

``params`` has three optional mappings: ``estimator`` (constructor overrides),
``fit`` (TabNet max_epochs/batch_size/virtual_batch_size only), and ``reduction``
(EG eps/max_iter/difference_bound/nu/eta0/run_linprog_step). Every resolved setting
is returned. Seed, thread, device and validation access cannot be overridden via
these mappings. Callers identify non-default settings as their own recipe.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import inspect
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from research.methods.base import PredictionOutput, check_seed

EG_VERSION = "0.14.0"
EG_SOURCE_SHA256 = "c122873af9c6654962c97072eb9abecfcb05c862bf03ae6173231d7e0c364e2e"
EG_ORACLE_SOURCE_SHA256 = "09876c77c94df28b16cd5c8227010e6e73effdd6d7c65337984a283b4944b040"
# Fixed independently of the observed COMPAS residual: the documented default
# primal feasibility tolerance of SciPy 1.17.1 linprog(method="highs-ds"), used
# without options by the pinned Fairlearn LP. This is NOT G's score tolerance.
EG_PRIMAL_FEASIBILITY_TOLERANCE = 1e-7
EG_PROBABILITY_POLICY = {
    "policy": "effective_bernoulli_upper_endpoint",
    "primal_feasibility_tolerance": EG_PRIMAL_FEASIBILITY_TOLERANCE,
    "tolerance_source": "SciPy 1.17.1 highs-ds documented default primal feasibility tolerance; pinned Fairlearn supplies no options",
    "in_range_scores": "unchanged; weights are never renormalized",
    "upper_endpoint": "only solver-feasible nonnegative mixtures; preserve upstream probability >= uniform decisions",
    "negative_or_nonfinite": "reject; no lower-endpoint correction",
    "raw_values": "retained in raw_eg_decision_probabilities arrays",
}


def canonicalize_eg_decision_probabilities(scores, weights):
    """Represent upstream Bernoulli decisions with explicit feasible endpoints.

    A small LP equality residual can make sum(weights) exceed one. For every
    uniform draw in [0,1), p>=u and 1>=u agree when p>1. Consequently this upper
    replacement preserves decisions, while normalizing all weights would alter
    in-range probabilities. Global PredictionOutput validation stays strict.

    The separate gamma_n allowance bounds floating dot-product accumulation,
    scaled by sum(abs(weights)); it does not explain or license an LP residual.
    """
    raw = np.asarray(scores, dtype=np.float64)
    mixture = np.asarray(weights, dtype=np.float64)
    if raw.ndim != 1 or not len(raw) or mixture.ndim != 1 or not len(mixture):
        raise ValueError("EG probability contract requires nonempty one-dimensional arrays")
    audit = {**EG_PROBABILITY_POLICY, "raw_min": float(np.min(raw)), "raw_max": float(np.max(raw)),
             "raw_sha256": hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
             "weight_count": len(mixture), "active_weight_count": int(np.count_nonzero(mixture)),
             "corrected_upper_count": 0, "max_upper_excursion": float(max(0., np.max(raw)-1.))}

    def reject(message):
        error = FloatingPointError(message)
        error.diagnostics = {"eg_probability_contract": {**audit, "status": "rejected"},
                             "eg_mixture_weights": mixture.tolist(),
                             "raw_invalid_probability_values": np.unique(raw[(raw < 0) | (raw > 1) | ~np.isfinite(raw)]).tolist()}
        raise error

    if not np.isfinite(raw).all() or not np.isfinite(mixture).all():
        reject("EG probabilities and mixture weights must be finite")
    if (raw < 0).any() or (mixture < 0).any():
        reject("EG negative probabilities or mixture weights are retained as numerical failures")
    try:
        total = math.fsum(float(weight) for weight in mixture)
    except OverflowError:
        reject("EG mixture sum is not finite")
    audit.update({"weight_sum": total, "weight_sum_residual": total-1.})
    if abs(total-1.) > EG_PRIMAL_FEASIBILITY_TOLERANCE:
        reject("EG mixture sum exceeds the declared LP feasibility budget")
    n_epsilon = len(mixture)*np.finfo(np.float64).eps
    if n_epsilon >= 1:
        reject("EG mixture is too large for the declared summation bound")
    gamma = n_epsilon/(1.-n_epsilon)
    upper = float(np.nextafter(total*(1.+gamma), np.inf))
    audit["summation_upper_bound"] = upper
    if (raw > 1.+EG_PRIMAL_FEASIBILITY_TOLERANCE).any() or (raw > upper).any():
        reject("EG probability exceeds the declared feasibility or summation bound")
    corrected = raw.copy()
    above = corrected > 1.
    corrected[above] = 1.
    audit.update({"corrected_upper_count": int(above.sum()), "status": "accepted"})
    return corrected, audit


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float_parameter": str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot serialize resolved parameter of type {type(value).__name__}")


def _binary(values, name: str, n: int | None = None) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or (n is not None and len(array) != n) or not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must be an aligned one-dimensional binary array")
    return array.astype(int)


def _matrix(X, columns: int | None = None) -> np.ndarray:
    array = np.asarray(X, dtype=float)
    if array.ndim != 2 or not len(array) or not array.shape[1] or not np.isfinite(array).all():
        raise ValueError("Predictors must be a nonempty finite numeric matrix; preprocess before fitting")
    if columns is not None and array.shape[1] != columns:
        raise ValueError("Predictor count differs from the fitted feature schema")
    return array


def _weights(values, n: int) -> np.ndarray:
    weights = np.asarray(values, dtype=float)
    if (weights.shape != (n,) or not np.isfinite(weights).all() or (weights < 0).any()
            or not np.isfinite(weights.sum()) or weights.sum() <= 0):
        raise ValueError("Sample weights must be aligned, finite, nonnegative and have positive total mass")
    return weights


def _weight_summary(weights: np.ndarray) -> dict:
    return {"count": len(weights), "sum": float(weights.sum()), "min": float(weights.min()),
            "max": float(weights.max()), "nonzero_count": int(np.count_nonzero(weights)),
            "sha256_float64": hashlib.sha256(np.asarray(weights, dtype="<f8").tobytes()).hexdigest()}


def reweighing_weights(y, groups) -> np.ndarray:
    """Training-only Kamiran/Calders weights for original unit-weight rows.

    w(a,y) = n(a) n(y) / (N n(a,y)), matching AIF360 0.6.1 Reweighing on
    unit instance weights. Empty group/label cells fail instead of dividing by
    zero or silently replacing an infeasible condition.
    """
    y = _binary(y, "labels")
    groups = _binary(groups, "groups", len(y))
    if not len(y):
        raise ValueError("Cannot fit Reweighing on an empty training partition")
    result = np.empty(len(y), dtype=float)
    for group in (0, 1):
        for label in (0, 1):
            mask = (groups == group) & (y == label)
            count = int(mask.sum())
            if count == 0:
                raise ValueError(f"Reweighing requires nonempty training cell A={group}, Y={label}")
            result[mask] = float((groups == group).sum() * (y == label).sum()) / (len(y) * count)
    return result


class _WeightAuditedEstimator(ClassifierMixin, BaseEstimator):
    """Cloneable EG oracle that records weights passed to the actual estimator."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            raise ValueError("EG oracle did not supply its cost-sensitive sample weights")
        weights = _weights(sample_weight, len(y))
        self.fit_weight_summary_ = _weight_summary(weights)
        self.estimator.fit(X, y, sample_weight=weights)
        self.classes_ = self.estimator.classes_
        self.n_features_in_ = self.estimator.n_features_in_
        return self

    def predict(self, X):
        return self.estimator.predict(X)


def _check_eg_source() -> dict:
    from fairlearn.reductions import ExponentiatedGradient
    from fairlearn.reductions._exponentiated_gradient._lagrangian import _Lagrangian
    version = importlib.metadata.version("fairlearn")
    paths = {"exponentiated_gradient": Path(inspect.getfile(ExponentiatedGradient)),
             "oracle": Path(inspect.getfile(_Lagrangian))}
    actual = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if version != EG_VERSION or actual != {"exponentiated_gradient": EG_SOURCE_SHA256,
                                            "oracle": EG_ORACLE_SOURCE_SHA256}:
        raise RuntimeError("EG probability/oracle source differs from verified Fairlearn 0.14.0; re-audit before use")
    return {"fairlearn_version": version, "verified_source_hashes": actual,
            "probability_adapter": "ExponentiatedGradient._pmf_predict(X)[:, 1]",
            "probability_semantics": "probability of a positive randomized decision, not calibrated outcome risk"}


def _make_estimator(model_name: str, seed: int, threads: int, overrides: dict):
    if model_name == "LR":
        defaults = {"C": 1.0, "solver": "lbfgs", "max_iter": 2000, "l1_ratio": 0.0,
                    "class_weight": None, "random_state": seed}
        return LogisticRegression(**(defaults | overrides))
    if model_name == "RF":
        defaults = {"n_estimators": 100, "max_depth": None, "class_weight": None,
                    "random_state": seed, "n_jobs": threads}
        return RandomForestClassifier(**(defaults | overrides))
    if model_name == "XGBoost":
        from xgboost import XGBClassifier
        defaults = {"n_estimators": 100, "objective": "binary:logistic", "random_state": seed,
                    "n_jobs": threads, "device": "cpu"}
        return XGBClassifier(**(defaults | overrides))
    if model_name == "LightGBM":
        from lightgbm import LGBMClassifier
        defaults = {"n_estimators": 100, "objective": "binary", "random_state": seed,
                    "n_jobs": threads, "device_type": "cpu"}
        return LGBMClassifier(**(defaults | overrides))
    raise ValueError(f"Unsupported estimator family: {model_name}")


@dataclass
class FittedClassical:
    estimator: Any
    model_name: str
    method: str
    feature_names: tuple[str, ...]
    threads: int
    resolved_params: dict
    diagnostics: dict

    def predict(self, X, groups, prediction_seed: int = 3000) -> PredictionOutput:
        prediction_seed = check_seed(prediction_seed, "prediction_seed")
        X = _matrix(X, len(self.feature_names))
        _binary(groups, "groups", len(X))
        with threadpool_limits(limits=self.threads):
            if self.method == "eg":
                _check_eg_source()
                raw_scores = np.asarray(self.estimator._pmf_predict(X), dtype=float)[:, 1]
                labels = np.asarray(self.estimator.predict(X, random_state=prediction_seed), dtype=int)
                try:
                    scores, audit = canonicalize_eg_decision_probabilities(
                        raw_scores, np.asarray(self.estimator.weights_, dtype=float))
                except FloatingPointError as error:
                    error.diagnostics = {**self.diagnostics, **error.diagnostics}
                    raise
                # Upstream is called unchanged; independently verify that the
                # saved effective probabilities reproduce its actual decisions.
                replayed = (scores >= np.random.RandomState(prediction_seed).rand(len(scores))).astype(int)
                if not np.array_equal(labels, replayed):
                    error = FloatingPointError("EG effective probability replay differs from upstream decisions")
                    error.diagnostics = {**self.diagnostics, "eg_probability_contract": audit}
                    raise error
                self.diagnostics["eg_probability_contract"] = dict(EG_PROBABILITY_POLICY)
                self.diagnostics.setdefault("eg_probability_observations", {})[audit["raw_sha256"]] = audit
                return PredictionOutput(labels, scores, "decision_probability",
                                        {"prediction_seed": prediction_seed,
                                         "randomized_decisions": True,
                                         "raw_eg_decision_probabilities": raw_scores.copy(),
                                         "eg_upper_endpoint_correction": raw_scores > 1.}).validate(len(X))
            X_model = X.astype(np.float32) if self.model_name == "TabNet" else X
            if self.model_name == "LightGBM":
                import pandas as pd
                # LightGBM assigns names even when fitted on a NumPy matrix.
                # Reuse those exact ordered names instead of triggering a false
                # sklearn feature-name mismatch warning at every prediction.
                X_model = pd.DataFrame(X, columns=self.estimator.feature_name_)
            if self.model_name == "TabNet":
                import torch
                previous_threads = torch.get_num_threads()
                try:
                    torch.set_num_threads(self.threads)
                    scores_2d = np.asarray(self.estimator.predict_proba(X_model), dtype=float)
                finally:
                    torch.set_num_threads(previous_threads)
            else:
                scores_2d = np.asarray(self.estimator.predict_proba(X_model), dtype=float)
            positive = np.flatnonzero(np.asarray(self.estimator.classes_) == 1)
            if len(positive) != 1:
                raise ValueError("Fitted classifier does not expose exactly one favorable class")
            scores = scores_2d[:, int(positive[0])]
            labels = (scores >= 0.5).astype(int)
        return PredictionOutput(labels, scores, "outcome_probability",
                                {"prediction_seed": prediction_seed,
                                 "randomized_decisions": False,
                                 "decision_rule": "favorable score >= 0.5"}).validate(len(X))

    def close(self) -> None:
        """Classical CPU models hold no externally managed session."""


def fit_classical(model_name, X, y, groups, *, feature_names, training_seed,
                  threads=6, sample_weights=None, method="baseline", params=None) -> FittedClassical:
    seed = check_seed(training_seed, "training_seed")
    if isinstance(threads, (bool, np.bool_)) or not isinstance(threads, (int, np.integer)) or threads < 1:
        raise ValueError("threads must be a positive integer")
    threads = int(threads)
    X = _matrix(X)
    y = _binary(y, "labels", len(X))
    groups = _binary(groups, "groups", len(X))
    if set(y) != {0, 1}:
        raise ValueError("Training requires both labels; no substitute classifier is fitted")
    feature_names = tuple(feature_names)
    if len(feature_names) != X.shape[1] or len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature names must be unique and aligned with predictor columns")
    if method not in {"baseline", "reweighing", "eg"}:
        raise ValueError("method must be baseline, reweighing, or eg")
    if method == "reweighing" and sample_weights is None:
        raise ValueError("Reweighing must receive explicitly fitted training weights")
    if method != "reweighing" and sample_weights is not None:
        raise ValueError("External sample weights are allowed only for the named Reweighing arm")
    weights = None if sample_weights is None else _weights(sample_weights, len(y))
    params = dict(params or {})
    if set(params) - {"estimator", "fit", "reduction"}:
        raise ValueError("params accepts only estimator, fit, and reduction mappings")
    overrides = dict(params.get("estimator", {}))
    if set(overrides) & {"random_state", "seed", "n_jobs", "nthread", "num_threads", "device", "device_type", "device_name"}:
        raise ValueError("Seed, thread and device settings must use the explicit adapter contract")
    if model_name not in {"LR", "RF", "XGBoost", "LightGBM", "TabNet"}:
        raise ValueError(f"Unknown classical model family {model_name}")
    if model_name != "TabNet" and params.get("fit"):
        raise ValueError("Fit overrides are supported only for TabNet")
    if method != "eg" and params.get("reduction"):
        raise ValueError("Reduction overrides apply only to EG")
    if method == "eg" and model_name not in {"LR", "RF"}:
        raise ValueError("The approved EG matrix is restricted to LR and RF")
    resolved = {"model_name": model_name, "method": method, "training_seed": seed,
                "threads": threads, "feature_names": list(feature_names), "device": "cpu",
                "sklearn_version": importlib.metadata.version("scikit-learn")}
    diagnostics = {"fit_rows": len(y), "input_sample_weights": None if weights is None else _weight_summary(weights),
                   "weight_routing": "none" if weights is None else "estimator.fit(sample_weight)",
                   "training_seed_role": "fixed declared seed; lbfgs LR is deterministic for fixed inputs"
                   if model_name == "LR" else "estimator RNG",
                   "validation_or_test_used_for_training": False}
    with threadpool_limits(limits=threads):
        if model_name == "TabNet":
            estimator, tab_params, tab_diag = _fit_tabnet(X, y, seed, threads, weights, overrides,
                                                          dict(params.get("fit", {})))
            resolved.update(tab_params)
            diagnostics.update(tab_diag)
        else:
            estimator = _make_estimator(model_name, seed, threads, overrides)
            resolved["estimator"] = _json_value(estimator.get_params(deep=False))
            if model_name == "LR":
                resolved["effective_regularization"] = "L2 when l1_ratio=0 and finite C; sklearn 1.8 penalty sentinel retained"
            if method == "eg":
                source_info = _check_eg_source()
                from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
                reduction = {"difference_bound": 0.01, "eps": 0.01, "max_iter": 50,
                             "nu": None, "eta0": 2.0, "run_linprog_step": True}
                provided = dict(params.get("reduction", {}))
                if set(provided) - set(reduction):
                    raise ValueError("Unknown EG reduction setting")
                reduction.update(provided)
                for a in (0, 1):
                    for label in (0, 1):
                        if not ((groups == a) & (y == label)).any():
                            raise ValueError("EG EqualizedOdds requires all four training group/label cells")
                estimator = ExponentiatedGradient(
                    _WeightAuditedEstimator(estimator),
                    EqualizedOdds(difference_bound=reduction["difference_bound"]),
                    **{key: value for key, value in reduction.items() if key != "difference_bound"},
                    sample_weight_name="sample_weight",
                )
                estimator.fit(X, y, sensitive_features=groups)
                resolved["reduction"] = reduction | {"constraint": "EqualizedOdds", "sample_weight_name": "sample_weight"}
                resolved["probability_adapter"] = source_info
                resolved["eg_probability_contract"] = dict(EG_PROBABILITY_POLICY)
                diagnostics.update({"weight_routing": "EG clones weighted estimator and passes signed-cost-derived weights",
                                    "best_gap": float(estimator.best_gap_), "best_iteration": int(estimator.best_iter_),
                                    "iterations": int(estimator.last_iter_) + 1,
                                    "internal_fit_count": int(estimator.n_oracle_calls_),
                                    "internal_dummy_fit_count": int(estimator.n_oracle_calls_dummy_returned_),
                                    "oracle_execution_seconds": list(estimator.oracle_execution_times_),
                                    "mixture_weights": {str(k): float(v) for k, v in estimator.weights_.items()},
                                    "support_weight_audits": {str(k): getattr(v, "fit_weight_summary_", None)
                                                             for k, v in estimator.predictors_.items()},
                                    "oracle_cloning": "sklearn.base.clone; each oracle receives identical declared estimator seed"})
            else:
                estimator.fit(X, y, **({} if weights is None else {"sample_weight": weights}))
                if hasattr(estimator, "n_iter_"):
                    diagnostics["iterations"] = _json_value(estimator.n_iter_)
                if model_name == "XGBoost":
                    import json
                    resolved["xgboost_version"] = importlib.metadata.version("xgboost")
                    resolved["booster_config"] = json.loads(estimator.get_booster().save_config())
                if model_name == "LightGBM":
                    resolved["lightgbm_version"] = importlib.metadata.version("lightgbm")
                    resolved["booster_params"] = _json_value(estimator.booster_.params)
                    resolved["library_feature_names"] = list(estimator.feature_name_)
    return FittedClassical(estimator, model_name, method, feature_names, threads, resolved, diagnostics)


def _fit_tabnet(X, y, seed, threads, weights, overrides, fit_overrides):
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier
    from torch.optim import Adam
    if set(fit_overrides) - {"max_epochs", "batch_size", "virtual_batch_size"}:
        raise ValueError("Only TabNet max_epochs, batch_size, virtual_batch_size may be overridden")
    defaults = {"n_d": 16, "n_a": 16, "n_steps": 3, "optimizer_fn": Adam,
                "optimizer_params": {"lr": 0.02}, "seed": seed, "device_name": "cpu", "verbose": 0}
    fit_params = {"max_epochs": 50, "batch_size": 1024, "virtual_batch_size": 128,
                  "patience": 0, "num_workers": 0, "drop_last": False, "pin_memory": False,
                  "eval_set": None, "compute_importance": True} | fit_overrides
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            estimator = TabNetClassifier(**(defaults | overrides))
            estimator.fit(X.astype(np.float32), y, weights=0 if weights is None else weights,
                          **fit_params)
    finally:
        torch.set_num_threads(previous_threads)
    params = {"estimator": _json_value(estimator.get_params()), "fit": fit_params,
              "pytorch_tabnet_version": importlib.metadata.version("pytorch-tabnet"),
              "torch_version": importlib.metadata.version("torch")}
    diagnostics = {"weight_routing": "uniform shuffled batches" if weights is None else
                   "TabNet WeightedRandomSampler: replacement, N draws per epoch; not a weighted loss",
                   "sampler_rng": "Torch CPU generator seeded with training_seed; model and sampler share declared stream",
                   "early_stopping": False, "drop_last": False,
                   "loss_history": _json_value(estimator.history["loss"]),
                   "epochs_completed": len(estimator.history["loss"])}
    return estimator, params, diagnostics
