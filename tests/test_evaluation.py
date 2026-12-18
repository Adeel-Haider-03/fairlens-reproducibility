"""Hand-calculated fixtures for the controlled outcome/group conventions."""

import json
import unittest

import numpy as np

from research.evaluation import evaluate_predictions


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        # Group 0: TP=3, FN=1, FP=2, TN=2. Group 1: TP=1, FN=1, FP=1, TN=3.
        self.y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0])
        self.pred = np.array([1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0])
        self.groups = np.array([0] * 8 + [1] * 6)

    def test_hand_calculated_confusions_and_signed_gaps(self):
        result = evaluate_predictions(self.y, self.pred, self.groups)
        metrics = result["overall"]["metrics"]
        counts = result["overall"]["counts"]
        self.assertEqual(counts, {
            "n": 14, "true_positive": 4, "true_negative": 5,
            "false_positive": 3, "false_negative": 2,
            "actual_favorable": 6, "actual_adverse": 8,
            "predicted_favorable": 7, "predicted_adverse": 7,
        })
        expected = {
            "accuracy": 9 / 14, "balanced_accuracy": (4 / 6 + 5 / 8) / 2,
            "precision": 4 / 7, "recall": 4 / 6, "f1": 8 / 13,
            "specificity": 5 / 8, "adverse_precision": 5 / 7, "adverse_recall": 5 / 8,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(metrics[key]["value"], value)
            self.assertEqual(metrics[key]["valid_count"], 1)
        fairness = result["fairness"]
        for key, value in {"spd": 5 / 8 - 2 / 6, "di": (5 / 8) / (2 / 6),
                           "eod": 0.25, "tpr_gap": 0.25, "fpr_gap": 0.25,
                           "aod": 0.25, "equalized_odds_gap": 0.25}.items():
            self.assertAlmostEqual(fairness[key]["value"], value)
        self.assertEqual(result["by_group"]["0"]["counts"]["true_positive"], 3)
        self.assertEqual(result["by_group"]["1"]["counts"]["true_negative"], 3)
        self.assertNotEqual(metrics["accuracy"]["value"], round(9 / 14, 4))
        json.dumps(result, allow_nan=False)

    def test_complement_changes_eod_to_negative_old_fpr_gap(self):
        # Unequal original TPR/FPR gaps prevents a simple sign flip from passing.
        predicted = self.pred.copy()
        predicted[8] = 0
        original = evaluate_predictions(self.y, predicted, self.groups)
        complement = evaluate_predictions(1 - self.y, 1 - predicted, self.groups)
        self.assertAlmostEqual(complement["fairness"]["eod"]["value"],
                               -original["fairness"]["fpr_gap"]["value"])
        self.assertNotEqual(complement["fairness"]["eod"]["value"],
                            -original["fairness"]["eod"]["value"])
        self.assertAlmostEqual(complement["fairness"]["spd"]["value"],
                               -original["fairness"]["spd"]["value"])

    def test_known_ranking_average_precision_and_auc(self):
        result = evaluate_predictions([0, 1, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1],
                                      [0.1, 0.4, 0.35, 0.8], score_semantics="outcome_probability")
        metrics = result["overall"]["metrics"]
        self.assertEqual(metrics["auroc"]["value"], 1.0)
        self.assertEqual(metrics["average_precision"]["value"], 1.0)
        self.assertAlmostEqual(metrics["brier_score"]["value"], (0.01 + 0.36 + 0.1225 + 0.04) / 4)
        # Positive ranks 1 and 3 imply AP=(1 + 2/3)/2 and AUROC=3/4.
        result = evaluate_predictions([0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 1, 1],
                                      [0.1, 0.35, 0.4, 0.8], score_semantics="decision_probability")
        self.assertAlmostEqual(result["overall"]["metrics"]["average_precision"]["value"], 5 / 6)
        self.assertEqual(result["overall"]["metrics"]["auroc"]["value"], 0.75)
        self.assertIsNone(result["overall"]["metrics"]["brier_score"]["value"])

    def test_scores_are_not_replaced_by_hard_predictions(self):
        result = evaluate_predictions(self.y, self.pred, self.groups)
        for key in ("auroc", "average_precision"):
            metric = result["overall"]["metrics"][key]
            self.assertIsNone(metric["value"])
            self.assertEqual(metric["valid_count"], 0)
            self.assertIn("No scores", metric["reason"])

    def test_empty_group_and_single_class_have_explicit_undefined_metrics(self):
        result = evaluate_predictions([0, 0], [0, 1], [0, 0], [0.2, 0.8],
                                      score_semantics="outcome_probability")
        self.assertEqual(result["by_group"]["1"]["counts"]["n"], 0)
        self.assertIsNone(result["fairness"]["spd"]["value"])
        self.assertIsNone(result["fairness"]["di"]["value"])
        for key in ("recall", "balanced_accuracy", "auroc", "average_precision"):
            self.assertIsNone(result["overall"]["metrics"][key]["value"])
            self.assertIsNotNone(result["overall"]["metrics"][key]["reason"])
        self.assertEqual(result["overall"]["metrics"]["precision"]["value"], 0)
        self.assertEqual(result["overall"]["metrics"]["f1"]["value"], 0)
        json.dumps(result, allow_nan=False)

    def test_di_zero_infinite_and_indeterminate_cases(self):
        for predictions, expected, reason in (
            ([0, 0, 0, 0], None, "0/0"),
            ([1, 1, 0, 0], None, "infinite"),
            ([0, 0, 1, 1], 0.0, None),
        ):
            result = evaluate_predictions([0, 1, 0, 1], predictions, [0, 0, 1, 1])
            self.assertEqual(result["fairness"]["di"]["value"], expected)
            if reason:
                self.assertIn(reason, result["fairness"]["di"]["reason"])
            json.dumps(result, allow_nan=False)

    def test_constant_and_low_utility_are_independent(self):
        constant = evaluate_predictions([0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 1, 1])
        self.assertTrue(constant["diagnostics"]["constant_predictions"])
        self.assertTrue(constant["diagnostics"]["near_constant_predictions"])
        self.assertFalse(constant["diagnostics"]["low_utility"])
        poor = evaluate_predictions([0, 0, 0, 1], [1, 1, 1, 0], [0, 0, 1, 1])
        self.assertFalse(poor["diagnostics"]["constant_predictions"])
        self.assertFalse(poor["diagnostics"]["near_constant_predictions"])
        self.assertTrue(poor["diagnostics"]["low_utility"])

    def test_near_constant_boundary_matches_approved_guard_range(self):
        for positive_count, expected in ((1, True), (2, False), (98, False), (99, True)):
            result = evaluate_predictions([0, 1] * 50, [1] * positive_count + [0] * (100 - positive_count), [0, 1] * 50)
            self.assertEqual(result["diagnostics"]["near_constant_predictions"], expected)
            self.assertFalse(result["diagnostics"]["constant_predictions"])
            self.assertEqual(result["diagnostics"]["near_constant_threshold"], 0.02)

    def test_rejects_invalid_inputs_without_silent_drops(self):
        invalid = [
            (([], [], []), {}),
            (([0, 1], [0], [0, 1]), {}),
            (([0, 2], [0, 1], [0, 1]), {}),
            (([0, 1], [0, 1], [0, np.nan]), {}),
            (([[0], [1]], [0, 1], [0, 1]), {}),
            (([0, 1], [0, 1], [0, 1], [0.2, 0.8]), {}),
            (([0, 1], [0, 1], [0, 1]), {"score_semantics": "outcome_probability"}),
            (([0, 1], [0, 1], [0, 1], [0.2, np.inf]), {"score_semantics": "ranking_score"}),
            (([0, 1], [0, 1], [0, 1], [0.2, 1.1]), {"score_semantics": "outcome_probability"}),
            (([0, 1], [0, 1], [0, 1], [0.2]), {"score_semantics": "ranking_score"}),
            (([0, 1], [0, 1], [0, 1]), {"near_constant_threshold": 0.5}),
            (([0, 1], [0, 1], [0, 1]), {"near_constant_threshold": float("nan")}),
        ]
        for args, kwargs in invalid:
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    evaluate_predictions(*args, **kwargs)

    def test_ranking_scores_allow_values_outside_probability_range(self):
        result = evaluate_predictions([0, 1], [0, 1], [0, 1], [-5, 7],
                                      score_semantics="ranking_score")
        self.assertEqual(result["overall"]["metrics"]["auroc"]["value"], 1.0)
        self.assertIsNone(result["overall"]["metrics"]["brier_score"]["value"])


if __name__ == "__main__":
    unittest.main()
