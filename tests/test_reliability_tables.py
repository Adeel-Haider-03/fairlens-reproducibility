"""Check how the A tables communicate event-specific populations and uncertainty."""

from functools import lru_cache
import unittest

from scripts.paired_statistics import wilson_interval
from scripts.reliability_tables import DATASET_NAMES, render_dataset, render_overview


interval = lru_cache(maxsize=None)(wilson_interval)


def event(k, n, *, fixed=False, missing=0):
    return {"numerator": k, "evaluable": n, "rate": k / n if n else None,
            "structural_reason": "support rule" if fixed else None,
            "wilson95": None if fixed or not n else interval(k, n),
            "excluded": {str(1000 + i): "prediction blocked" for i in range(missing)}}


def fixture(dataset):
    return {
        "dataset": dataset, "test_rows": 1100, "test_entities": 1098,
        "systems": {
            "CEO(ADB)": {
                "fit_failure": event(1, 30), "prediction_failure": event(0, 29),
                "blocked": 1, "completed": 29, "constant_predictions": event(0, 29, missing=1),
                "near_constant_predictions": event(1, 29, missing=1),
            },
            "Guard[50]": {
                "fit_failure": None, "prediction_failure": None, "blocked": 0, "completed": 30,
                "constant_predictions": event(0, 30), "near_constant_predictions": event(0, 30),
            },
        },
        "comparisons": [
            {"contrast": "C5", "tag": "ceo-adb", "left": "CEO(ADB)", "right": "ADB",
             "joint_improvement": event(0, 29, missing=1), "recall_deterioration": event(2, 28, missing=2)},
            {"contrast": "C7", "tag": "guard-50-rw-rf", "left": "Guard[50]", "right": "RW-RF",
             "joint_improvement": event(0, 30, fixed=True), "recall_deterioration": event(0, 30, fixed=True)},
        ],
        "guards": [
            {"threshold": 50, "acceptance": event(0, 30, fixed=True), "fallback": event(30, 30, fixed=True),
             "deterioration": event(0, 0), "selected_fallback_failure": event(0, 30),
             "structural_support_rejection": True},
        ],
    }


class ReliabilityTableTests(unittest.TestCase):
    def test_fixed_choice_unavailable_deterioration_and_zero_stochastic_failure(self):
        text = render_dataset(fixture("german"), "evidence.json")
        self.assertIn("| 50 | No (fixed, 0/30) | Yes (fixed, 30/30) | — | 0/30 · 0.0% [0.0, 11.4] |", text)
        self.assertIn("no accepted candidates", text)
        self.assertNotIn("0/0", text)
        self.assertIn("](evidence.json)", text)
        self.assertIn("1,100 held-out rows from 1,098 entities", text)

    def test_blocked_predictions_and_metric_exclusions_have_distinct_denominators(self):
        text = render_dataset(fixture("german"), "evidence.json")
        self.assertIn("| C5 | CEO(ADB) | ADB | 0/29 · 0.0% [0.0, 11.7]† | 2/28 · 7.1% [2.0, 22.6]† |", text)
        self.assertIn("| CEO(ADB) | 1/30 · 3.3% [0.6, 16.7] | 0/29 · 0.0% [0.0, 11.7] | 1 | 29 |", text)
        self.assertIn("| CEO(ADB) | 0/29 · 0.0% [0.0, 11.7]† | 1/29 · 3.4% [0.6, 17.2]† |", text)

    def test_overview_aligns_by_contrast_and_preserves_dataset_order(self):
        reports = {ds: fixture(ds) for ds in reversed(DATASET_NAMES)}
        reports["compas"]["comparisons"][0]["joint_improvement"] = event(3, 30)
        reports["compas"]["comparisons"].reverse()
        text = render_overview(reports)
        self.assertIn("| C5 | CEO(ADB) | ADB | 0/29† | 3/30 | 0/29† | 0/29† |", text)
        self.assertIn("| [German Credit](german-a-reliability.md) | 1,100 | 1 | 1 | 0 | 1 |", text)
        self.assertIn("| Adult Census | 50 | No (fixed, 0/30) | Yes (fixed, 30/30) | — | 0/30 |", text)
        reports["german"]["comparisons"][0]["right"] = "NN"
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            render_overview(reports)

    def test_variable_event_cannot_be_displayed_as_fixed(self):
        report = fixture("adult")
        report["guards"][0]["acceptance"] = event(29, 30, fixed=True)
        with self.assertRaisesRegex(ValueError, "cannot vary"):
            render_dataset(report, "evidence.json")
