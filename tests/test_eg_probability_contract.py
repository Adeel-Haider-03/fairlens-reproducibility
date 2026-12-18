"""Nontraining regressions for EG's explicit solver-feasibility score contract."""
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.run import configure_cpu
configure_cpu(6)

import numpy as np
import pandas as pd
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
from sklearn.linear_model import LogisticRegression

from research.campaign_stages import prediction_payload
from research.frozen import decision_state, replay
from research.methods.base import PredictionOutput
from research.methods.classical import (
    EG_PRIMAL_FEASIBILITY_TOLERANCE,
    FittedClassical,
    canonicalize_eg_decision_probabilities,
)


# Exact nonzero weights retained by the separately recorded COMPAS diagnostic.
OBSERVED_WEIGHTS = np.array([
    0.9709207602332587, 0.014644144874548588, 0.014435094892197187,
])


def static_upstream_eg():
    """Use installed Fairlearn prediction code with fixed binary oracle outputs."""
    X = np.array([
        [0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0],
        [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
    ], dtype=float)
    estimator = ExponentiatedGradient(LogisticRegression(), EqualizedOdds())
    estimator.weights_ = pd.Series(OBSERVED_WEIGHTS.copy())
    estimator._hs = [lambda rows, column=column: np.asarray(rows)[:, column].astype(int)
                     for column in range(3)]
    # No estimator.fit call is needed or permitted by these prediction fixtures.
    groups = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    adapter = FittedClassical(estimator, "RF", "eg", ("a", "b", "c"), 1, {}, {})
    return estimator, adapter, X, groups


class EGProbabilityContractTests(unittest.TestCase):
    def test_observed_twenty_ulp_residual_is_recorded_without_mutating_inputs(self):
        high = math.fsum(OBSERVED_WEIGHTS)
        self.assertEqual(high.hex(), "0x1.0000000000014p+0")
        raw = np.array([0., .5, high, .75])
        before = raw.copy()
        weights_before = OBSERVED_WEIGHTS.copy()
        corrected, audit = canonicalize_eg_decision_probabilities(raw, OBSERVED_WEIGHTS)
        np.testing.assert_array_equal(raw, before)
        np.testing.assert_array_equal(OBSERVED_WEIGHTS, weights_before)
        np.testing.assert_array_equal(corrected, [0., .5, 1., .75])
        self.assertEqual(audit["weight_sum"], high)
        self.assertEqual(audit["weight_sum_residual"], high-1.)
        self.assertEqual(audit["corrected_upper_count"], 1)
        self.assertEqual(audit["max_upper_excursion"], high-1.)
        self.assertEqual(audit["active_weight_count"], 3)
        self.assertEqual(audit["primal_feasibility_tolerance"], 1e-7)
        self.assertTrue(audit["tolerance_source"])
        json.dumps(audit, allow_nan=False)

    def test_in_range_scores_are_bitwise_preserved_including_signed_zero(self):
        raw = np.array([-0., 0., np.nextafter(0., 1.), .1, .5,
                        np.nextafter(1., 0.), 1.], dtype=np.float64)
        corrected, audit = canonicalize_eg_decision_probabilities(raw, [.5, .5])
        self.assertEqual(corrected.tobytes(), raw.tobytes())
        self.assertEqual(audit["corrected_upper_count"], 0)

    def test_endpoint_handling_preserves_every_representative_uniform_boundary(self):
        raw = np.array([0., .1, .5, np.nextafter(1., 0.), 1., math.fsum(OBSERVED_WEIGHTS)])
        corrected, _ = canonicalize_eg_decision_probabilities(raw, OBSERVED_WEIGHTS)
        draws = np.concatenate(([0., np.nextafter(0., 1.), .1, .5, np.nextafter(1., 0.)],
                                np.random.RandomState(19).rand(1000)))
        np.testing.assert_array_equal(raw[:, None] >= draws, corrected[:, None] >= draws)

    def test_documented_solver_budget_is_independent_of_observed_ulp_count(self):
        self.assertEqual(EG_PRIMAL_FEASIBILITY_TOLERANCE, 1e-7)
        # A feasible residual larger than the diagnostic still follows the same
        # solver-based rule; it is not a tolerance fitted to the observed 20 ULPs.
        upper = 1. + 5e-8
        corrected, _ = canonicalize_eg_decision_probabilities([upper, .7], [upper])
        np.testing.assert_array_equal(corrected, [1., .7])
        lower = 1. - 5e-8
        corrected, _ = canonicalize_eg_decision_probabilities([0., lower], [lower])
        np.testing.assert_array_equal(corrected, [0., lower])

    def test_negative_nonfinite_and_larger_scores_fail_instead_of_clipping(self):
        for bad in (np.nextafter(0., -1.), -1e-3, np.nan, np.inf, -np.inf, 1.+2e-7):
            with self.subTest(score=bad), self.assertRaises(FloatingPointError):
                canonicalize_eg_decision_probabilities([.5, bad], [.5, .5])

    def test_invalid_weights_fail_even_when_scores_are_in_range(self):
        for weights in ([np.nan], [np.inf], [-np.inf], [1., -np.nextafter(0., 1.)],
                        [0.], [1.+2e-7], [1.-2e-7]):
            with self.subTest(weights=weights), self.assertRaises(FloatingPointError):
                canonicalize_eg_decision_probabilities([0., .5], weights)

    def test_weighted_sum_bound_is_tighter_than_the_solver_budget(self):
        # Both the raw probability and weight sum satisfy the coarse solver
        # budget, but the raw value cannot be this mixture of binary outputs.
        with self.assertRaises(FloatingPointError):
            canonicalize_eg_decision_probabilities([1.+5e-8], [.5, .5])
        with self.assertRaises(FloatingPointError):
            canonicalize_eg_decision_probabilities([1.], [1.-5e-8])

    def test_malformed_vector_shapes_are_input_errors(self):
        for scores, weights in (([[.5]], [1.]), ([.5], [[1.]]), ([.5], [])):
            with self.subTest(scores=scores, weights=weights), self.assertRaises(ValueError):
                canonicalize_eg_decision_probabilities(scores, weights)

    def test_global_probability_validation_remains_strict(self):
        high = np.nextafter(1., np.inf)
        for semantics in ("outcome_probability", "decision_probability"):
            with self.subTest(semantics=semantics), self.assertRaises(ValueError):
                PredictionOutput(np.array([1]), np.array([high]), semantics).validate(1)

    def test_installed_upstream_predictions_and_all_thirty_frozen_seeds_agree(self):
        estimator, model, X, groups = static_upstream_eg()
        raw = estimator._pmf_predict(X)[:, 1]
        self.assertGreater(raw.max(), 1.)
        with patch.object(ExponentiatedGradient, "fit", side_effect=AssertionError("No fitting in replay fixture")):
            first = model.predict(X, groups, 3000)
            np.testing.assert_array_equal(first.extra["raw_eg_decision_probabilities"], raw)
            np.testing.assert_array_equal(first.extra["eg_upper_endpoint_correction"], raw > 1)
            np.testing.assert_array_equal(first.scores[raw <= 1], raw[raw <= 1])
            arrays = {"test_scores": first.scores, "test_labels": first.labels, "test_groups": groups,
                      "test_extra_raw_eg_decision_probabilities": raw.copy()}
            state = decision_state("EG-RF", model.diagnostics)
            for seed in range(3000, 3030):
                live = model.predict(X, groups, seed)
                expected = estimator.predict(X, random_state=seed)
                frozen = replay(state, arrays, "test", seed, live.score_semantics)
                np.testing.assert_array_equal(live.labels, expected)
                np.testing.assert_array_equal(frozen.labels, expected)
                np.testing.assert_array_equal(frozen.scores, live.scores)
        json.dumps(model.diagnostics, allow_nan=False)

    def test_prediction_stage_retains_raw_scores_without_refitting(self):
        estimator, model, X, groups = static_upstream_eg()
        output = model.predict(X, groups, 3000)
        arrays = {}
        for part in ("validation", "test"):
            arrays.update({f"{part}_sample_ids": np.array([f"{part}-{i}" for i in range(len(X))]),
                f"{part}_y_true": np.tile([0, 1], 4), f"{part}_groups": groups,
                f"{part}_labels": output.labels, f"{part}_scores": output.scores})
            for key, value in output.extra.items():
                if isinstance(value, np.ndarray):
                    arrays[f"{part}_extra_{key}"] = value
        source = SimpleNamespace(config={"context": {}}, status="success", run_id="static-eg-fixture",
            diagnostics={"score_semantics": {part: "decision_probability" for part in ("validation", "test")},
                         "frozen_state": decision_state("EG-RF", model.diagnostics)},
            arrays=lambda: {key: value.copy() for key, value in arrays.items()})
        with patch.object(ExponentiatedGradient, "fit", side_effect=AssertionError("No fitting in prediction stage")):
            payload = prediction_payload({"context": {}, "spec": {"prediction_seed": 3029}}, source)
        self.assertEqual(payload["resolved_params"]["refits"], 0)
        for part in ("validation", "test"):
            for key in ("raw_eg_decision_probabilities", "eg_upper_endpoint_correction"):
                name = f"{part}_extra_{key}"
                np.testing.assert_array_equal(payload["predictions"][name], arrays[name])
            np.testing.assert_array_equal(payload["predictions"][f"{part}_labels"],
                                          estimator.predict(X, random_state=3029))


if __name__ == "__main__":
    unittest.main()
