import json
import unittest

import numpy as np

from research.methods.resampling import make_resampling_pair


class ResamplingTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array(["d:3", "d:1", "d:4", "d:2"])
        self.y = np.array([1, 0, 0, 1])
        self.groups = np.array([1, 0, 1, 0])
        self.weights = np.array([1.0, 4.0, 2.0, 3.0])

    def draw(self, **kwargs):
        return make_resampling_pair(self.ids, self.y, self.groups, self.weights, **kwargs)

    def test_common_uniforms_inverse_cdf_and_row_alignment(self):
        pair = self.draw()
        self.assertEqual(pair["uniform"].metadata["common_uniforms"], pair["weighted"].metadata["common_uniforms"])
        X = np.column_stack([self.y, self.groups, np.arange(4)])
        for draw in pair.values():
            self.assertEqual(len(draw.indices), len(self.ids))
            np.testing.assert_array_equal(X[draw.indices, 0], self.y[draw.indices])
            np.testing.assert_array_equal(X[draw.indices, 1], self.groups[draw.indices])
            self.assertEqual(draw.metadata["sampled_ids"], self.ids[draw.indices].tolist())
            cumulative = np.cumsum(draw.metadata["probabilities"])
            cumulative[-1] = 1.0
            expected = [draw.metadata["stable_source_ids"][np.searchsorted(cumulative, u, side="right")]
                        for u in draw.metadata["common_uniforms"]]
            self.assertEqual(expected, draw.metadata["sampled_ids"])
            self.assertEqual(sum(draw.metadata["multiplicities"]), len(self.ids))
            self.assertEqual(sum(draw.metadata["sampled_group_label_counts"].values()), len(self.ids))
            json.dumps(draw.metadata, allow_nan=False)

    def test_reordering_input_and_changing_features_cannot_change_drawn_ids(self):
        original = self.draw()
        permutation = np.array([2, 0, 3, 1])
        reordered = make_resampling_pair(self.ids[permutation], self.y[permutation],
                                         self.groups[permutation], self.weights[permutation])
        for name in original:
            self.assertEqual(original[name].metadata, reordered[name].metadata)
            np.testing.assert_array_equal(self.ids[original[name].indices],
                                          self.ids[permutation][reordered[name].indices])
        # Matrix encodings and model seeds are deliberately absent from the API.
        self.assertEqual(original["weighted"].metadata, self.draw()["weighted"].metadata)

    def test_uniform_weights_give_identical_matched_draws(self):
        pair = make_resampling_pair(self.ids, self.y, self.groups, np.ones(4))
        np.testing.assert_array_equal(pair["weighted"].indices, pair["uniform"].indices)
        self.assertEqual(pair["weighted"].metadata["probabilities"], pair["uniform"].metadata["probabilities"])

    def test_zero_probability_rows_are_never_selected(self):
        pair = make_resampling_pair(self.ids, self.y, self.groups, [0, 1, 0, 0])
        np.testing.assert_array_equal(pair["weighted"].indices, [1, 1, 1, 1])
        self.assertEqual(pair["weighted"].metadata["unique_row_count"], 1)

    def test_duplicate_ids_invalid_weights_or_noninteger_seed_fail(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            make_resampling_pair(["a", "a"], [0, 1], [0, 1], [1, 1])
        for weights in ([0, 0, 0, 0], [1, -1, 1, 1], [1, np.nan, 1, 1], [1, 2]):
            with self.assertRaises(ValueError):
                make_resampling_pair(self.ids, self.y, self.groups, weights)
        with self.assertRaises(ValueError):
            self.draw(sampler_seed=5000.5)


if __name__ == "__main__":
    unittest.main()
