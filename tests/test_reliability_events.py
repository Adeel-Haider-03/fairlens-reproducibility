"""Boundary cases for the registered reliability denominators and inference rules."""
from fractions import Fraction as F
from types import SimpleNamespace
import unittest

from scripts import reliability_events as events


def metrics(ba=80, gap=10, group0=70, group1=80):
    return dict(zip((*events.PERFORMANCE, *events.RECALL),
                    [F(v, 100) for v in (ba, gap, group0, group1)]))


def evaluated(predictions):
    n = len(predictions)
    return events.evaluate_run(SimpleNamespace(y_true=[1, 0] * (n // 2), decisions=predictions,
                                               groups=[0, 0, 1, 1] * (n // 4)))


class ReliabilityEventTests(unittest.TestCase):
    def test_inclusive_ba_loss_strict_gap_and_strict_recall_boundaries(self):
        right = metrics()
        left = metrics(78, 9, 68, 78)
        self.assertTrue(events.compare(left, right, "joint_improvement"))
        self.assertFalse(events.compare(left, right, "recall_deterioration"))
        self.assertFalse(events.compare(metrics(77, 9), right, "joint_improvement"))
        self.assertFalse(events.compare(metrics(90, 10), right, "joint_improvement"))
        for lhs in (metrics(group0=67), metrics(group1=77)):
            self.assertTrue(events.compare(lhs, right, "recall_deterioration"))

    def test_reconstructs_registered_metrics_and_strict_minority_boundary(self):
        row = evaluated([1, 1, 0, 0])
        self.assertEqual([row[k] for k in (*events.PERFORMANCE, *events.RECALL)], [F(1, 2), 1, 1, 0])
        for n, expected in ((0, (True, True)), (1, (False, True)), (2, (False, False)), (98, (False, False))):
            result = evaluated([1] * n + [0] * (100 - n))
            self.assertEqual(tuple(result[key] for key in events.FLAGS), expected)

    def test_undefined_and_missing_are_specific_to_required_inputs(self):
        missing_negatives = events.evaluate_run(SimpleNamespace(y_true=[1, 1, 1, 0], groups=[0, 0, 1, 1],
                                                               decisions=[1, 1, 0, 1]))
        left = {1000: missing_negatives, 1001: "Candidate blocked", 1002: metrics(79, 8)}
        right = {1002: metrics(), 1001: metrics(), 1000: metrics()}
        result = events.paired_events(left, right)
        joint, recall = result["joint_improvement"], result["recall_deterioration"]
        self.assertEqual(joint["positive_seeds"], [1002])
        self.assertEqual(joint["evaluable"], 1)
        self.assertIn("equalized_odds_gap", joint["excluded"][1000])
        self.assertEqual(recall["positive_seeds"], [1000])
        self.assertEqual(recall["excluded"], {1001: "Candidate blocked"})
        self.assertEqual(recall["triggered_by_seed"], {1000: ["group_1_recall"]})
        with self.assertRaises(ValueError):
            events.paired_events(left, {1000: metrics()})

    def test_zero_events_no_trials_and_fixed_value_are_distinct(self):
        none = events.event({0: "No prediction"})
        self.assertEqual(none["evaluable"], 0)
        self.assertIsNone(none["rate"])
        self.assertIsNone(none["wilson95"])
        observed = dict.fromkeys(range(30), False)
        stochastic = events.event(observed)
        self.assertAlmostEqual(stochastic["wilson95"][1], 0.1135133931739688)
        self.assertEqual(stochastic["independent_seed_trials"], 30)
        fixed = events.event(observed, "Same comparator by design")
        self.assertIs(fixed["single_value"], False)
        self.assertIsNone(fixed["independent_seed_trials"])
        self.assertIsNone(fixed["wilson95"])
        with self.assertRaises(ValueError):
            events.event({0: True, 1: False}, "Fixed")
        with self.assertRaises(ValueError):
            events.event({0: None})

    def test_separate_fit_attempt_prediction_attempt_and_completed_run(self):
        inputs = {0: {"fit_status": "failed", "fit_failure_class": "numerical", "prediction_status": "blocked",
                      "prediction_run_id": "blocked", "system": "CEO", "root_failure": {"run_id": "root"}},
                  1: {"fit_status": "success", "prediction_status": "failed", "prediction_run_id": "pred", "system": "CEO"},
                  2: {"fit_status": "success", "prediction_status": "completed"}}
        values = {0: events.unavailable(inputs[0]), 1: events.unavailable(inputs[1]), 2: evaluated([1]*4)}
        result = events.system_events(inputs, values, {"training_seed_insensitivity_verified": False})
        self.assertEqual(result["fit_failure"]["positive_seeds"], [0])
        self.assertEqual(result["fit_failure"]["evaluable"], 3)
        self.assertEqual(result["prediction_failure"]["positive_seeds"], [1])
        self.assertEqual(result["prediction_failure"]["evaluable"], 2)
        self.assertIn("root", result["prediction_failure"]["excluded"][0])
        self.assertEqual(result["constant_predictions"]["evaluable"], 1)
        self.assertEqual(result["near_constant_predictions"]["positive_seeds"], [2])

    def test_guard_conditioning_and_either_test_deterioration(self):
        policy = {"threshold": 25, "decisions": 6, "candidate_selected": 4, "fallback_selected": 2,
                  "structural_support_rejection": False, "selected_failures": 1}
        rows = {s: {"selected_role": "candidate" if s < 4 else "fallback",
                    "fallback_status": "failed" if s in (3, 4) else "success", "triggers": ["accuracy"]}
                for s in range(6)}
        candidates = {0: metrics(79, 9), 1: metrics(81, 11), 2: metrics(), 3: metrics(), 4: metrics(), 5: metrics(60)}
        fallbacks = {s: "Failed fallback" if s in (3, 4) else metrics() for s in range(6)}
        g = events.guard_events(policy, rows, candidates, fallbacks)
        self.assertEqual(g["acceptance"]["numerator"], 4)
        self.assertEqual(g["fallback"]["evaluable"], 6)
        self.assertEqual(g["deterioration"]["positive_seeds"], [0, 1])
        self.assertEqual(g["deterioration"]["triggered_by_seed"],
                         {0: ["lower_balanced_accuracy"], 1: ["higher_equalized_odds_gap"]})
        self.assertEqual(g["deterioration"]["evaluable"], 3)
        self.assertEqual(g["deterioration"]["eligible"], 4)
        self.assertTrue(g["deterioration"]["valid_only"])
        self.assertIn("Failed fallback", g["deterioration"]["excluded"][3])
        self.assertEqual(g["selected_fallback_failure"]["positive_seeds"], [4])
        self.assertEqual(g["selected_fallback_failure"]["evaluable"], 2)
        self.assertFalse(g["selected_fallback_failure"]["valid_only"])

    def test_forced_support_rejection_does_not_fix_forest_failures(self):
        policy = {"threshold": 50, "decisions": 1, "candidate_selected": 0, "fallback_selected": 1,
                  "structural_support_rejection": True, "selected_failures": 0}
        rows = {0: {"selected_role": "fallback", "fallback_status": "success", "triggers": ["support"]}}
        g = events.guard_events(policy, rows, {}, {})
        self.assertIs(g["acceptance"]["single_value"], False)
        self.assertIs(g["fallback"]["single_value"], True)
        self.assertIsNone(g["deterioration"]["rate"])
        self.assertIsNotNone(g["selected_fallback_failure"]["wilson95"])
