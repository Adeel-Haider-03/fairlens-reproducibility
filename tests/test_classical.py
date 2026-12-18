import json
import unittest

import numpy as np
from sklearn.base import clone

from research.methods.classical import (
    EG_SOURCE_SHA256, FittedClassical, _WeightAuditedEstimator, fit_classical, reweighing_weights,
)


def fixture():
    groups = np.repeat([0, 1], 40)
    y = np.array([0] * 30 + [1] * 10 + [0] * 10 + [1] * 30)
    X = groups.astype(float).reshape(-1, 1)
    return X, y, groups


class ClassicalTests(unittest.TestCase):
    def fit(self, family="LR", **kwargs):
        X, y, groups = fixture()
        return fit_classical(family, X, y, groups, feature_names=["group_copy"],
                             training_seed=1000, threads=1, **kwargs)

    def test_reweighing_hand_calculated_and_training_marginals_preserved(self):
        groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        labels = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        weights = reweighing_weights(labels, groups)
        np.testing.assert_allclose(weights, [2/3, 2/3, 2/3, 2, 2, 2/3, 2/3, 2/3])
        self.assertAlmostEqual(weights.sum(), 8.0)
        for a in (0, 1):
            for y in (0, 1):
                self.assertAlmostEqual(weights[(groups == a) & (labels == y)].sum(), 2.0)
        with self.assertRaisesRegex(ValueError, "nonempty training cell"):
            reweighing_weights([0, 0, 1], [0, 0, 1])

    def test_deterministic_decision_rule_includes_exact_half(self):
        class HalfEstimator:
            classes_ = np.array([0, 1])

            def predict_proba(self, X):
                return np.tile([0.5, 0.5], (len(X), 1))

            def predict(self, X):
                raise AssertionError("Controlled threshold must not use library tie-breaking")

        model = FittedClassical(HalfEstimator(), "RF", "baseline", ("x",), 1, {}, {})
        output = model.predict([[0], [1]], [0, 1], 3000)
        np.testing.assert_array_equal(output.labels, [1, 1])

    def test_lr_rf_weight_routing_has_observable_positive_control(self):
        X, y, groups = fixture()
        for family in ("LR", "RF"):
            with self.subTest(family=family):
                baseline = self.fit(family)
                weighted = self.fit(family, method="reweighing", sample_weights=reweighing_weights(y, groups))
                base = baseline.predict(X, groups, 3000)
                rw = weighted.predict(X, groups, 3000)
                self.assertGreater(np.max(np.abs(base.scores - rw.scores)), 0.1)
                self.assertEqual(rw.score_semantics, "outcome_probability")
                self.assertEqual(weighted.diagnostics["weight_routing"], "estimator.fit(sample_weight)")
                self.assertEqual(weighted.resolved_params["estimator"]["random_state"], 1000)
                np.testing.assert_array_equal(rw.scores, weighted.predict(X, groups, 3029).scores)
                json.dumps(weighted.resolved_params, allow_nan=False)
                json.dumps(weighted.diagnostics, allow_nan=False)

    def test_eg_scores_are_weighted_hard_decisions_and_rng_matches_public_predict(self):
        X, _, groups = fixture()
        for family in ("LR", "RF"):
            with self.subTest(family=family):
                model = self.fit(family, method="eg", params={"reduction": {"max_iter": 8}})
                output = model.predict(X, groups, 3011)
                expected = np.zeros(len(X))
                for index, weight in model.estimator.weights_.items():
                    expected += weight * model.estimator.predictors_[index].predict(X)
                np.testing.assert_allclose(output.scores, expected, atol=1e-14)
                np.testing.assert_array_equal(output.labels,
                    (expected >= np.random.RandomState(3011).rand(len(X))).astype(int))
                np.testing.assert_array_equal(output.labels, model.predict(X, groups, 3011).labels)
                np.testing.assert_array_equal(output.scores, model.predict(X, groups, 3012).scores)
                self.assertEqual(output.score_semantics, "decision_probability")
                self.assertGreater(model.diagnostics["internal_fit_count"], 0)
                self.assertEqual(model.resolved_params["probability_adapter"]["verified_source_hashes"]
                                 ["exponentiated_gradient"], EG_SOURCE_SHA256)
                audited = [p for p in model.estimator.predictors_ if isinstance(p, _WeightAuditedEstimator)]
                self.assertTrue(audited)
                for oracle in audited:
                    self.assertEqual(oracle.estimator.random_state, 1000)
                    self.assertAlmostEqual(oracle.fit_weight_summary_["sum"], len(X))
                json.dumps(model.resolved_params, allow_nan=False)
                json.dumps(model.diagnostics, allow_nan=False)

    def test_weight_audit_wrapper_is_cloneable_and_not_prefitted(self):
        from sklearn.linear_model import LogisticRegression
        original = _WeightAuditedEstimator(LogisticRegression(random_state=14))
        copied = clone(original)
        self.assertIsNot(copied.estimator, original.estimator)
        self.assertEqual(copied.estimator.random_state, 14)
        with self.assertRaisesRegex(ValueError, "did not supply"):
            copied.fit([[0], [1]], [0, 1])

    def test_invalid_or_mislabelled_weight_paths_fail(self):
        X, y, groups = fixture()
        with self.assertRaisesRegex(ValueError, "explicitly fitted"):
            self.fit(method="reweighing")
        with self.assertRaisesRegex(ValueError, "only for"):
            self.fit(sample_weights=np.ones(len(X)))
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.fit(method="reweighing", sample_weights=[1, 2])
        with self.assertRaisesRegex(ValueError, "explicit adapter"):
            self.fit(params={"estimator": {"random_state": 42}})
        with self.assertRaisesRegex(ValueError, "restricted"):
            self.fit("XGBoost", method="eg")
        with self.assertRaises(ValueError):
            fit_classical("LR", X, y, groups, feature_names=["g"], training_seed=1000.5)

    def test_supporting_boosters_run_and_honor_seed_and_weights(self):
        X, y, groups = fixture()
        for family in ("XGBoost", "LightGBM"):
            with self.subTest(family=family):
                model = self.fit(family, method="reweighing", sample_weights=reweighing_weights(y, groups),
                                 params={"estimator": {"n_estimators": 3}})
                output = model.predict(X, groups, 3000)
                self.assertEqual(len(output.scores), len(X))
                self.assertEqual(model.resolved_params["estimator"]["random_state"], 1000)
                self.assertEqual(model.resolved_params["estimator"]["n_jobs"], 1)
                json.dumps(model.resolved_params, allow_nan=False)

    def test_tabnet_uses_declared_seed_sampler_weights_and_no_early_stopping(self):
        X, y, groups = fixture()
        args = dict(method="reweighing", sample_weights=reweighing_weights(y, groups),
                    params={"estimator": {"n_d": 4, "n_a": 4, "n_steps": 1},
                            "fit": {"max_epochs": 2, "batch_size": 32, "virtual_batch_size": 8}})
        model = self.fit("TabNet", **args)
        output = model.predict(X, groups, 3000)
        self.assertEqual(model.resolved_params["estimator"]["seed"], 1000)
        self.assertEqual(model.diagnostics["epochs_completed"], 2)
        self.assertFalse(model.diagnostics["early_stopping"])
        self.assertIn("WeightedRandomSampler", model.diagnostics["weight_routing"])
        repeated = self.fit("TabNet", **args).predict(X, groups, 3000)
        np.testing.assert_array_equal(output.labels, repeated.labels)
        np.testing.assert_allclose(output.scores, repeated.scores, atol=1e-7, rtol=0)
        json.dumps(model.resolved_params, allow_nan=False)
        json.dumps(model.diagnostics, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
