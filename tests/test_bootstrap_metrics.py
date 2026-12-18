"""Compare the weighted bootstrap kernel to explicit row duplication."""

import unittest

import numpy as np

from research.evaluation import evaluate_predictions
from scripts.bootstrap_metrics import BootstrapMetrics


class BootstrapMetricsTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 0, 1, 1, 1, 1, 0, 0])
        self.groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.predictions = np.array([0, 1, 1, 0, 0, 1, 1, 0])
        self.scores = np.array([.1, .5, .5, .9, .5, .5, .9, .1])

    def test_kernel_agrees_with_metrics_on_explicitly_resampled_observations(self):
        multiplicities = np.array([
            [2, 0, 1, 3, 1, 1, 0, 2],  # Ties, dropped rows and repeated rows.
            [0, 1, 0, 0, 0, 0, 2, 1],  # No positive labels.
            [0, 0, 1, 0, 1, 2, 0, 0],  # No negative labels.
            [1, 1, 2, 1, 0, 0, 0, 0],  # No group-1 observations.
        ])
        kernel = BootstrapMetrics(self.y, self.groups, self.predictions, self.scores, "outcome_probability")
        batch = kernel.evaluate(multiplicities)
        for draw, weights in enumerate(multiplicities):
            idx = np.repeat(np.arange(len(self.y)), weights)
            oracle = evaluate_predictions(self.y[idx], self.predictions[idx], self.groups[idx],
                                          self.scores[idx], score_semantics="outcome_probability")
            expected = {name: entry["value"] for name, entry in oracle["fairness"].items()}
            for prefix, block in [("", oracle["overall"]), ("group_0.", oracle["by_group"]["0"]),
                                  ("group_1.", oracle["by_group"]["1"])]:
                expected.update({prefix + key: value for key, value in block["counts"].items()})
                for family in ("rates", "metrics"):
                    expected.update({prefix + key: metric["value"] for key, metric in block[family].items()})
            for name, value in expected.items():
                with self.subTest(draw=draw, endpoint=name):
                    if value is None:
                        self.assertTrue(np.isnan(batch[name][draw]))
                    else:
                        self.assertAlmostEqual(float(batch[name][draw]), value, places=13)

    def test_tied_score_auc_and_average_precision_have_known_answers(self):
        # Positive score .5 beats one negative and ties the other. Score .9
        # beats both. AP changes only at tied score thresholds.
        kernel = BootstrapMetrics(self.y[:4], self.groups[:4], self.predictions[:4], self.scores[:4],
                                  "decision_probability", ["auroc", "average_precision", "brier_score"])
        metrics = kernel.evaluate(np.ones((1, 4), dtype=int))
        self.assertAlmostEqual(metrics["auroc"][0], 7 / 8)
        self.assertAlmostEqual(metrics["average_precision"][0], 5 / 6)
        self.assertTrue(np.isnan(metrics["brier_score"][0]))

    def test_absent_scores_do_not_turn_hard_decisions_into_rankings(self):
        kernel = BootstrapMetrics(self.y, self.groups, self.predictions,
                                  endpoints=["auroc", "average_precision", "brier_score"])
        metrics = kernel.evaluate(np.ones((1, self.y.size), dtype=int))
        for values in metrics.values():
            self.assertTrue(np.isnan(values[0]))

    def test_directional_di_and_log_di_keep_zero_infinite_and_indeterminate_cases(self):
        cases = (([0, 1, 1, 1], .5), ([0, 0, 1, 1], 0.),
                 ([1, 1, 0, 0], None), ([0, 0, 0, 0], None))
        for decisions, expected in cases:
            with self.subTest(decisions=decisions):
                kernel = BootstrapMetrics([0, 1, 0, 1], [0, 0, 1, 1], decisions, endpoints=["di", "log_di"])
                result = kernel.evaluate(np.ones((1, 4), dtype=int))
                if expected is None:
                    self.assertTrue(np.isnan(result["di"][0]))
                else:
                    self.assertEqual(result["di"][0], expected)
                if expected is None or expected == 0.:
                    self.assertTrue(np.isnan(result["log_di"][0]))
                else:
                    self.assertAlmostEqual(result["log_di"][0], np.log(expected))


if __name__ == "__main__":
    unittest.main()
