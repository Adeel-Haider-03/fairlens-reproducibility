"""Structural P event certificates, threshold ties and event-specific denominators."""
from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import p_events as p, reliability_events as events


def run(labels):
    return SimpleNamespace(y_true=np.array([0, 1, 0, 1]), groups=np.array([0, 0, 1, 1]),
                           decisions=np.array(labels))


class EventTests(unittest.TestCase):
    def test_every_completion_of_small_row_bounds_is_enclosed(self):
        for states in product(((0, 0), (0, 1), (1, 1)), repeat=4):
            lo, hi = map(np.array, zip(*states))
            b = p.bounds(run(lo), lo, hi)
            for labels in product(*(set(pair) for pair in states)):
                x = events.evaluate_run(run(labels))
                for key in (*events.RECALL, p.BA, p.GAP):
                    self.assertLessEqual(b[key][0], x[key])
                    self.assertGreaterEqual(b[key][1], x[key])
                for key in events.FLAGS:
                    fixed = p._flag(b, key)
                    if fixed is not None:
                        self.assertEqual(x[key], fixed)

    def test_near_constant_threshold_is_strict(self):
        for lo, hi, fixed, near in [(0, 0, True, True), (1, 1, False, True), (2, 98, False, False),
                                    (98, 99, False, None), (99, 100, None, True), (0, 100, None, None)]:
            b = {"n": 100, "favorable_counts": (lo, hi)}
            self.assertIs(p._flag(b, events.FLAGS[0]), fixed)
            self.assertIs(p._flag(b, events.FLAGS[1]), near)

    def test_exact_margin_and_strict_gap(self):
        half, lower = F(1, 2), F(48, 100)
        keys = (*events.RECALL, p.BA, p.GAP)
        right = dict.fromkeys(keys, (half, half))
        left = dict.fromkeys(keys, (lower, lower))
        self.assertTrue(p._comparison(left, right, p.JOINT))
        self.assertFalse(p._comparison(left, right, p.LOSS))
        self.assertFalse(p._comparison(right, right, p.JOINT))
        left[events.RECALL[1]] = (0, F(47, 100))
        self.assertTrue(p._comparison(left, right, p.LOSS))
        left[events.RECALL[1]] = (0, half)
        self.assertIsNone(p._comparison(left, right, p.LOSS))
        left[p.BA] = (0, half)
        self.assertIsNone(p._comparison(left, right, p.JOINT))

    def test_event_specific_missingness_and_recall_groups(self):
        good = events.evaluate_run(run([0, 1, 0, 1]))
        poor = events.evaluate_run(run([1, 0, 1, 0]))
        left = {3000: {**poor, p.GAP: "undefined FPR"}, 3001: good, 3002: "blocked"}
        result = p.paired(left, dict.fromkeys(left, good), None, None)
        self.assertEqual(result[p.LOSS]["triggered_by_seed"], {3000: list(events.RECALL)})
        self.assertEqual(result[p.LOSS]["evaluable"], 2)
        self.assertEqual(result[p.JOINT]["evaluable"], 1)
        self.assertIn("undefined FPR", result[p.JOINT]["excluded"][3000])
        self.assertIsNotNone(result[p.JOINT]["wilson95"])
        with self.assertRaises(ValueError):
            p.paired(left, {3000: poor}, None, None)

    def test_unavailable_is_neither_false_nor_fixed(self):
        x = p._event({3000: "no pair"}, False, "recall")
        self.assertEqual(x["independent_seed_trials"], 0)
        for k in ("rate", "wilson95", "single_value", "structural_reason"):
            self.assertIsNone(x[k])

    def test_fixed_recall_without_fixed_decisions(self):
        control = run([0, 0, 0, 1])
        x = events.evaluate_run(control)
        fixed = p.bounds(control, control.decisions, control.decisions)
        b = p.bounds(control, control.decisions, np.ones(4, dtype=int))
        left = {3000: x, 3001: events.evaluate_run(run([0, 1, 0, 1]))}
        e = p.paired(left, dict.fromkeys(left, x), b, fixed)
        self.assertEqual(e[p.LOSS]["evaluable"], 2)
        self.assertIs(e[p.LOSS]["single_value"], False)
        self.assertIsNone(e[p.LOSS]["independent_seed_trials"])
        self.assertIsNone(e[p.LOSS]["wilson95"])
        self.assertEqual(e[p.JOINT]["positive_seeds"], [3001])
        self.assertIsNotNone(e[p.JOINT]["wilson95"])
        with self.assertRaisesRegex(ValueError, "contradicts"):
            p._event({3000: True}, False, "group recall")

    def test_inconclusive_support_preserves_zero_event_interval(self):
        x = run([0, 1, 0, 1])
        labels = dict.fromkeys(range(3000, 3030), events.evaluate_run(x))
        b = p.bounds(x, np.zeros(4), np.ones(4))
        for e in p.paired(labels, labels, b, b).values():
            self.assertEqual((e["numerator"], e["independent_seed_trials"]), (0, 30))
            self.assertAlmostEqual(e["wilson95"][1], .11351339317396873)

    def test_undefined_recall_prevents_certification(self):
        x = run([0, 1, 0, 0])
        x.y_true[3] = 0
        b = p.bounds(x, x.decisions, x.decisions)
        self.assertIsNone(b[p.GAP])
        self.assertIsNone(b[events.RECALL[1]])
        self.assertIsNone(p._comparison(b, b, p.LOSS))
        with self.assertRaises(ValueError):
            p.bounds(x, np.ones(4), np.zeros(4))


if __name__ == "__main__":
    unittest.main()
