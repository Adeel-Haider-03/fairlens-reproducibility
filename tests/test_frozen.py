import unittest
import numpy as np

from research.frozen import decision_state, replay
from research.methods.postprocessing import fit_postprocessor
from research.methods.base import PredictionOutput


class Parent:
    def predict(self, X, groups, prediction_seed=3000):
        scores = X[:,0]
        return PredictionOutput((scores >= .5).astype(int), scores, "outcome_probability")

    def fit(self, *args, **kwargs):
        raise AssertionError("Frozen prediction must not fit parent")


class FrozenTests(unittest.TestCase):
    def test_all_prediction_seeds_match_live_ceo_and_to(self):
        X = np.tile([.9,.8,.2,.1,.6,.55,.45,.4], 4).reshape(-1,1)
        y = np.tile([1,1,0,0,1,1,0,0], 4)
        groups = np.tile([0,0,0,0,1,1,1,1],4)
        for method in ("CEO", "TO"):
            model = fit_postprocessor(method, Parent(), X, y, groups, ["score"], parent_id="fixture")
            output = model.predict(X, groups)
            arrays = {"test_labels": output.labels, "test_scores": output.scores, "test_groups": groups,
                      "test_extra_parent_scores": X[:,0]}
            state = decision_state(method, model.diagnostics)
            for seed in range(3000,3030):
                expected = model.predict(X, groups, seed)
                actual = replay(state, arrays, "test", seed, output.score_semantics)
                np.testing.assert_array_equal(actual.labels, expected.labels)
                np.testing.assert_array_equal(actual.scores, expected.scores)

    def test_legacy_invalid_mix_rates_preserve_raw_library_comparisons(self):
        scores = np.array([.1,.9,.2,.8])
        arrays = {"test_scores": scores, "test_extra_parent_scores": scores,
                  "test_groups": np.array([0,0,1,1]), "test_labels": np.array([0,1,0,1])}
        state = decision_state("CEO", {"mix_rates": {"0":2.,"1":"NaN"}, "base_rates":{"0":.7,"1":.3}})
        actual = replay(state, arrays, "test", 3000, "outcome_probability")
        np.testing.assert_array_equal(actual.scores, [.7,.7,.2,.8])
        self.assertNotIn("decision_probabilities", actual.extra)

    def test_random_state_is_isolated(self):
        np.random.seed(73)
        expected = np.random.RandomState(73).rand(4)
        replay({"kind":"bernoulli"}, {"test_scores":np.array([.2,.8]),"test_groups":np.array([0,1])},
               "test",3000,"decision_probability")
        np.testing.assert_array_equal(np.random.rand(4),expected)


if __name__ == "__main__":
    unittest.main()
