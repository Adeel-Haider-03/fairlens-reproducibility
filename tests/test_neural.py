import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

from research.methods.aif_bridge import make_binary_dataset
from research.methods.neural import fit_neural
from research.preprocessing import PROTECTED_FEATURE


class NeuralTests(unittest.TestCase):
    def fixture(self, include=True):
        rng = np.random.RandomState(91)
        X = rng.normal(size=(64, 3))
        groups = np.tile([0, 1, 0, 1], 16)
        y = (X[:, 0] + rng.normal(size=64) > 0).astype(int)
        names = ["x0", "x1", "x2"]
        if include:
            X = np.column_stack([X, groups])
            names.append(PROTECTED_FEATURE)
        return X, y, groups, names

    def fit(self, X, y, groups, names, **kwargs):
        return fit_neural(X, y, groups, feature_names=names, training_seed=1000,
                          threads=1, params={"num_epochs": 2, "batch_size": 16,
                          "classifier_num_hidden_units": 8}, **kwargs)

    def test_aif_predictive_view_has_exactly_the_requested_columns(self):
        for included in (True, False):
            X, y, groups, names = self.fixture(included)
            dataset = make_binary_dataset(X, y, groups, names)
            np.testing.assert_array_equal(dataset.features, X)
            np.testing.assert_array_equal(dataset.protected_attributes.ravel(), groups)
            self.assertEqual(dataset.feature_names.count(PROTECTED_FEATURE), int(included))

    def test_adb_weight_invariance_with_weight_sensitive_positive_control(self):
        X, y, groups, names = self.fixture()
        weights = np.where(y == 1, 30.0, 0.1)
        first = self.fit(X, y, groups, names)
        second = self.fit(X, y, groups, names, sample_weights=weights)
        try:
            np.testing.assert_array_equal(first.predict(X, groups).scores, second.predict(X, groups).scores)
            self.assertFalse(first.diagnostics["instance_weights_consumed"])
            baseline = LogisticRegression().fit(X, y)
            weighted = LogisticRegression().fit(X, y, sample_weight=weights)
            self.assertGreater(np.max(np.abs(baseline.predict_proba(X) - weighted.predict_proba(X))), 0.1)
        finally:
            first.close()
            second.close()

    def test_neural_control_excluded_feature_and_numpy_rng_isolation(self):
        X, y, groups, names = self.fixture(False)
        np.random.seed(812)
        expected = np.random.RandomState(812).random_sample(3)
        model = self.fit(X, y, groups, names, debias=False)
        try:
            first = model.predict(X, groups, 3000)
            second = model.predict(X, groups, 3029)
            np.testing.assert_array_equal(first.scores, second.scores)
            np.testing.assert_array_equal(np.random.random_sample(3), expected)
            self.assertEqual(model.estimator.features_dim, 3)
            self.assertEqual(model.diagnostics["optimizer_steps"], 8)
            self.assertFalse(model.resolved_params["debias"])
        finally:
            model.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.predict(X, groups)

    def test_zero_update_recipe_fails_explicitly(self):
        X, y, groups, names = self.fixture()
        with self.assertRaisesRegex(ValueError, "zero updates"):
            fit_neural(X, y, groups, feature_names=names, training_seed=1000)


if __name__ == "__main__":
    unittest.main()
