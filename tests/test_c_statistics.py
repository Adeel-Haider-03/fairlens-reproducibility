"""Check registered C moments with known exact grids, exclusions and descriptive frequencies."""
from fractions import Fraction as F
import unittest

from scripts import c_statistics as c, reliability_events as events


BA, GAP = events.PERFORMANCE


def grid(func):
    return {s: {m: func(i, j) for j, m in enumerate(c.SEEDS)} for i, s in enumerate(c.SPLITS)}


class CrossedStatisticsTests(unittest.TestCase):
    def test_additive_levels_and_unequal_numbers_of_levels(self):
        mat = [[F(i + 2 * j) for j in range(3)] for i in range(2)]
        result = c.components(mat)
        self.assertEqual(result["degrees_of_freedom"], {"split": 1, "seed": 2, "residual": 2})
        self.assertEqual(result["raw"], {"split": .5, "seed": 4., "residual": 0.})
        self.assertEqual(result["raw"], result["truncated"])
        self.assertEqual(result["residual_label"], "interaction plus remaining implementation variation")

    def test_interaction_only_estimates_preserve_negatives(self):
        table = [[F(1), F(-1)], [F(-1), F(1)]]
        result = c.components(table)
        self.assertEqual(result["raw"], {"split": -2., "seed": -2., "residual": 4.})
        self.assertEqual(result["truncated"], {"split": 0., "seed": 0., "residual": 4.})
        self.assertEqual(result["sums_of_squares"], {"split": 0., "seed": 0., "residual": 4.})

    def test_additive_shift_and_scaling(self):
        mat = [[F((i ** 2 + 3 * i * j - j), 1200) for j in range(10)] for i in range(10)]
        one = c.components(mat)
        two = c.components([[2 * v + F(1, 7) for v in row] for row in mat])
        for k in one["raw"]:
            self.assertEqual(one["raw"][k] * 4, two["raw"][k])
        self.assertEqual(one["degrees_of_freedom"], {"split": 9, "seed": 9, "residual": 81})

    def test_constant_seed_outputs_produce_exact_zero_without_a_tolerance(self):
        result = c.endpoint(BA, grid(lambda i, j: {BA: F(11-i, 13)}))
        self.assertEqual(result["components"]["raw"]["seed"], 0.)
        self.assertEqual(result["components"]["raw"]["residual"], 0.)
        self.assertEqual(result["within_split_sd_spread"]["max"], 0.)
        self.assertEqual(result["seed_mean_spread"]["sample_sd"], 0.)
        self.assertTrue(result["components"]["raw"]["split"] > 0.)
        self.assertFalse(result["valid_only"])

    def test_missingness_is_local_to_each_endpoint_no_imputation_or_partial_anova(self):
        a = grid(lambda i, j: {BA: F(i, 30), GAP: F(1, 5)})
        b = grid(lambda i, j: {BA: F(j, 30), GAP: F(1, 4)})
        a[2004][1007][GAP] = "group has no positives"
        acc, gap = c.endpoint(BA, a, b), c.endpoint(GAP, a, b)
        self.assertEqual(acc["valid_cells"], 100)
        self.assertIsNotNone(acc["components"])
        self.assertEqual(acc["matrix"][4][7], -.1)
        self.assertEqual(gap["valid_cells"], 99)
        self.assertIsNone(gap["matrix"][4][7])
        self.assertEqual(gap["matrix"][7][4], -.05)
        self.assertEqual(gap["by_split"][4]["count"], 9)
        self.assertEqual(gap["by_seed"][7]["count"], 9)
        self.assertIsNone(gap["components"])
        self.assertEqual(gap["excluded"], {2004: {1007: {"left": "group has no positives"}}})

    def test_empty_and_singleton_split_levels(self):
        a = grid(lambda i, j: "blocked" if i == 0 or (i == 1 and j) else {BA: F(i + j, 20)})
        b = grid(lambda i, j: "failed" if i == j == 0 else {BA: F(j, 20)})
        row = c.endpoint(BA, a, b)
        self.assertEqual(row["by_split"][0]["count"], 0)
        self.assertIsNone(row["by_split"][0]["mean"])
        self.assertEqual(row["by_split"][1]["mean"], .05)
        self.assertIsNone(row["by_split"][1]["sample_sd"])
        self.assertEqual(row["within_split_sd_spread"]["count"], 8)
        self.assertEqual(row["split_mean_spread"]["count"], 9)
        self.assertEqual(row["excluded"][2000][1000], {"left": "blocked", "right": "failed"})
        self.assertEqual(row["valid_cells"], 81)
        empty = c.endpoint(BA, grid(lambda i, j: "unavailable"))
        self.assertIsNone(empty["cell_mean"])
        self.assertIsNone(empty["components"])

    def test_bad_shapes_and_unexplained_missing_values_rejected(self):
        for table in ([], [[F(1)]], [[F(1), F(2)], [F(1)]], [[F(1), F(2)], [None, F(2)]]):
            with self.assertRaises(ValueError):
                c.components(table)
        with self.assertRaises(ValueError):
            c.endpoint(BA, grid(lambda i, j: {BA: None}))

    def test_exact_study_margin_and_descriptive_denominators(self):
        def one(ba, gap, g0):
            return {BA: F(ba, 100), GAP: F(gap, 100), "group_0_recall": F(g0, 100), "group_1_recall": F(80, 100)}
        left = grid(lambda i, j: "blocked" if j == 0 else one(78, 19, 77))
        right = grid(lambda i, j: one(80, 20, 80))
        row = c.paired_events(left, right)
        for event in row.values():
            self.assertEqual(event["eligible"], 100)
            self.assertEqual(event["evaluable"], 90)
            self.assertEqual(event["numerator"], 90)
            self.assertEqual(event["by_split"][3]["positive_seeds"], list(range(1001, 1010)))
            self.assertNotIn("wilson95", event)

    def test_guard_acceptance_has_separate_deterioration_and_failure_denominators(self):
        choices = grid(lambda i, j: {"selected_role": "candidate" if j < 3 else "fallback",
                                     "triggers": ["support"] if j >= 3 else [],
                                     "gates": {"support": {"passed": j < 3}},
                                     "fallback_status": "failed" if j == 4 else "success"})
        raw = grid(lambda i, j: {BA: F(7, 10), GAP: F(1, 10)})
        fallback = grid(lambda i, j: "blocked" if j == 2 else {BA: F(8, 10), GAP: F(2, 10)})
        result = c.policy_events(choices, raw, fallback)
        self.assertEqual(result["acceptance"]["numerator"], 30)
        self.assertEqual(result["fallback"]["numerator"], 70)
        self.assertEqual(result["deterioration"]["eligible"], 30)
        self.assertEqual(result["deterioration"]["evaluable"], 20)
        self.assertEqual(result["deterioration"]["numerator"], 20)
        self.assertEqual(result["selected_fallback_failure"]["evaluable"], 70)
        self.assertEqual(result["selected_fallback_failure"]["numerator"], 10)
