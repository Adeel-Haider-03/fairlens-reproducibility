import json
import unittest
from unittest.mock import patch

import numpy as np

from research.methods.base import PredictionOutput
from research.methods.postprocessing import (
    PostprocessingFitError, _FrozenScoreEstimator, fit_postprocessor,
)


class ScoreParent:
    """Deterministic fitted parent; its only predictor is its score."""

    def __init__(self):
        self.fit_calls = 0
        self.predict_calls = []
        self.resolved_params = {"fixture": "already_fitted"}
        self.diagnostics = {}

    def fit(self, *args, **kwargs):
        self.fit_calls += 1
        raise AssertionError("Postprocessing must not refit its parent")

    def predict(self, X, groups, prediction_seed=3000):
        X = np.asarray(X)
        self.predict_calls.append((X.copy(), np.asarray(groups).copy(), prediction_seed))
        scores = X[:, 0].copy()
        return PredictionOutput((scores >= 0.5).astype(int), scores, "outcome_probability")


class PostprocessingTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([.9, .8, .2, .1, .6, .55, .45, .4]).reshape(-1, 1)
        self.y = np.array([1, 1, 0, 0] * 2)
        self.groups = np.array([0] * 4 + [1] * 4)

    def fit(self, method, parent=None, X=None):
        return fit_postprocessor(method, parent or ScoreParent(), self.X if X is None else X,
                                 self.y, self.groups, ["fixture_score"], parent_id="parent-123")

    def test_ceo_fit_uses_validation_scores_and_hand_computed_mixing(self):
        parent = ScoreParent()
        fitted = self.fit("CEO", parent)
        self.assertIs(fitted.parent, parent)
        self.assertEqual(parent.fit_calls, 0)
        self.assertEqual(len(parent.predict_calls), 1)
        np.testing.assert_array_equal(parent.predict_calls[0][0], self.X)
        np.testing.assert_array_equal(fitted.validation_parent_scores, self.X[:, 0])
        self.assertFalse(fitted.validation_parent_scores.flags.writeable)
        # Weighted costs: group0=.075, group1=.2125, trivial=.25.
        self.assertAlmostEqual(fitted.diagnostics["mix_rates"]["0"], (.2125 - .075) / (.25 - .075))
        self.assertEqual(fitted.diagnostics["mix_rates"]["1"], 0)
        self.assertEqual(fitted.diagnostics["base_rates"], {"0": .5, "1": .5})
        self.assertEqual(fitted.resolved_params["cost_constraint"], "weighted")
        json.dumps(fitted.diagnostics, allow_nan=False)

    def test_ceo_predictions_and_decision_probabilities_are_distinct(self):
        fitted = self.fit("CEO")
        repeated_X, repeated_groups = np.tile(self.X, (20, 1)), np.tile(self.groups, 20)
        output = fitted.predict(repeated_X, repeated_groups, prediction_seed=3001)
        again = fitted.predict(repeated_X, repeated_groups, prediction_seed=3001)
        other = fitted.predict(repeated_X, repeated_groups, prediction_seed=3002)
        np.testing.assert_array_equal(output.labels, again.labels)
        np.testing.assert_array_equal(output.scores, again.scores)
        self.assertFalse(np.array_equal(output.scores, other.scores))
        np.testing.assert_array_equal(output.labels, (output.scores >= .5).astype(int))
        p = output.extra["decision_probabilities"]
        self.assertAlmostEqual(p[2], fitted.diagnostics["mix_rates"]["0"])
        self.assertEqual(p[0], 1)
        self.assertEqual(output.score_semantics, "outcome_probability")
        self.assertEqual(output.extra["parent_id"], "parent-123")
        self.assertFalse(output.extra["calibration_assumed"])

    def test_ceo_restores_global_numpy_rng(self):
        parent = ScoreParent()
        np.random.seed(444)
        expected = np.random.random(5)
        np.random.seed(444)
        fitted = self.fit("CEO", parent)
        fitted.predict(self.X, self.groups, prediction_seed=3009)
        np.testing.assert_array_equal(np.random.random(5), expected)

    def test_explicit_ceo_constraints_use_distinct_costs(self):
        # group0 FNR/FPR=.15/.15; group1 FNR/FPR=.425/.425.
        # Both fnr/fpr trivial costs=.5; weighted is half the same costs.
        for cost in ("fnr", "fpr", "weighted"):
            parent = ScoreParent()
            fitted = fit_postprocessor("CEO", parent, self.X, self.y, self.groups,
                                      ["score"], parent_id="saved", cost_constraint=cost)
            self.assertEqual(fitted.resolved_params["cost_constraint"], cost)
            self.assertAlmostEqual(fitted.diagnostics["mix_rates"]["0"], (.425 - .15) / (.5 - .15))
            self.assertEqual(parent.fit_calls, 0)

    def test_constraints_rejected_for_to_and_unknown_ceo_cost(self):
        for method, cost in (("TO", "weighted"), ("CEO", "unknown")):
            with self.assertRaises(ValueError):
                fit_postprocessor(method, ScoreParent(), self.X, self.y, self.groups,
                                  ["score"], parent_id="saved", cost_constraint=cost)

    def test_ceo_invalid_mixing_is_failure_not_clamped(self):
        # Group0 inverted scores cost .425 exceeds the .25 trivial ceiling
        # available when degrading group1's .075 cost: required mix is 2.
        X = np.array([.1, .2, .8, .9, .9, .8, .2, .1]).reshape(-1, 1)
        with self.assertRaises(PostprocessingFitError) as context:
            self.fit("CEO", X=X)
        self.assertAlmostEqual(context.exception.diagnostics["mix_rates"]["1"], 2)
        json.dumps(context.exception.diagnostics, allow_nan=False)

    def test_legacy_ceo_retains_invalid_rates_and_exact_upstream_predictions(self):
        X = np.array([.1, .2, .8, .9, .9, .8, .2, .1]).reshape(-1, 1)
        fitted = fit_postprocessor("CEO", ScoreParent(), X, self.y, self.groups, ["score"],
                                  parent_id="saved", ceo_validity="legacy_library_comparison")
        self.assertAlmostEqual(fitted.algorithm.priv_mix_rate, 2)
        self.assertTrue(fitted.diagnostics["legacy_invalid_parameters"])
        # Raw uniform<2 comparison replaces every group1 score with its base
        # rate. The invalid algorithm parameter itself is never clamped.
        output = fitted.predict(X, self.groups)
        np.testing.assert_array_equal(output.scores[:4], X[:4, 0])
        np.testing.assert_array_equal(output.scores[4:], np.full(4, .5))
        self.assertAlmostEqual(fitted.algorithm.priv_mix_rate, 2)
        self.assertNotIn("decision_probabilities", output.extra)

    def test_legacy_ceo_preserves_nan_uniform_comparison(self):
        with self.assertWarns(RuntimeWarning):
            fitted = fit_postprocessor("CEO", ScoreParent(), np.full((8, 1), .5), self.y, self.groups,
                                      ["score"], parent_id="saved", ceo_validity="legacy_library_comparison")
        self.assertTrue(fitted.diagnostics["legacy_invalid_parameters"])
        output = fitted.predict(np.full((8, 1), .5), self.groups)
        np.testing.assert_array_equal(output.scores, np.full(8, .5))
        self.assertTrue(np.isnan(fitted.algorithm.unpriv_mix_rate))

    def test_ceo_nonfinite_mixing_is_failure_not_silently_zero(self):
        with self.assertWarns(RuntimeWarning):
            with self.assertRaises(PostprocessingFitError) as context:
                self.fit("CEO", X=np.full((8, 1), .5))
        self.assertEqual(context.exception.diagnostics["mix_rates"]["0"], "NaN")
        json.dumps(context.exception.diagnostics, allow_nan=False)

    def test_to_uses_same_parent_and_never_fits_score_estimator(self):
        parent = ScoreParent()
        with patch.object(_FrozenScoreEstimator, "fit", side_effect=AssertionError("Unexpected fit")):
            fitted = self.fit("TO", parent)
        self.assertIs(fitted.parent, parent)
        self.assertEqual(parent.fit_calls, 0)
        self.assertEqual(len(parent.predict_calls), 1)
        self.assertTrue(fitted.resolved_params["prefit"])
        self.assertEqual(fitted.resolved_params["constraints"], "equalized_odds")
        self.assertEqual(fitted.resolved_params["objective"], "accuracy_score")
        self.assertEqual(fitted.resolved_params["grid_size"], 1000)
        self.assertEqual(fitted.resolved_params["predict_method"], "predict_proba")
        json.dumps(fitted.diagnostics, allow_nan=False)

    def test_to_probability_adapter_matches_public_sampled_decisions(self):
        # Non-perfect group1 ranking requires randomized thresholds.
        X = np.array([.9, .8, .2, .1, .9, .7, .8, .6]).reshape(-1, 1)
        fitted = self.fit("TO", X=X)
        output = fitted.predict(X, self.groups, prediction_seed=3001)
        expected = (output.scores >= np.random.RandomState(3001).rand(len(X))).astype(int)
        np.testing.assert_array_equal(output.labels, expected)
        direct = fitted.algorithm._pmf_predict(X, sensitive_features=self.groups)[:, 1]
        np.testing.assert_array_equal(output.scores, direct)
        np.testing.assert_array_equal(output.scores, fitted.predict(X, self.groups, prediction_seed=3002).scores)
        self.assertEqual(output.score_semantics, "decision_probability")
        self.assertTrue(((output.scores > 0) & (output.scores < 1)).any())

    def test_postprocessing_requires_valid_outcome_probabilities_and_all_strata(self):
        for method in ("CEO", "TO"):
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, "both outcomes"):
                    fit_postprocessor(method, ScoreParent(), self.X, np.zeros(8), self.groups,
                                      ["fixture_score"], parent_id="parent")
                bad_parent = ScoreParent()
                bad_parent.predict = lambda X, groups, prediction_seed: PredictionOutput(
                    np.zeros(len(X)), np.full(len(X), .5), "decision_probability")
                with self.assertRaisesRegex(ValueError, "outcome probabilities"):
                    self.fit(method, bad_parent)

    def test_prediction_does_not_mutate_fitted_parameters_or_input(self):
        for method in ("CEO", "TO"):
            fitted = self.fit(method)
            before = json.dumps(fitted.diagnostics, sort_keys=True, allow_nan=False)
            X_copy = self.X.copy()
            fitted.predict(self.X, self.groups, prediction_seed=3007)
            self.assertEqual(before, json.dumps(fitted.diagnostics, sort_keys=True, allow_nan=False))
            np.testing.assert_array_equal(self.X, X_copy)

    def test_unverified_library_version_is_rejected(self):
        for method in ("CEO", "TO"):
            with self.subTest(method=method):
                with patch("research.methods.postprocessing.version", return_value="999.0"):
                    with self.assertRaisesRegex(RuntimeError, "verified adapter requires"):
                        self.fit(method)


if __name__ == "__main__":
    unittest.main()
