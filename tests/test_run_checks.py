"""Link public prediction scores to actual A/B comparisons, including unavailable runs."""
from statistics import mean
import unittest
from unittest.mock import patch

from scripts import run_checks as checks


class RunCalculationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = checks.run_results.verified_rows("controlled")
        cls.runs = {r["run_id"]: r for r in cls.rows}
        cls.german = checks._report("german-b")

    def test_published_results_match_per_run_arithmetic(self):
        with patch.object(checks.run_results, "verified_rows", return_value=self.rows) as read:
            summary = checks.verify()
        read.assert_called_once_with("controlled")
        self.assertEqual(summary, {
            "predictions": 4368, "blocked": 58,
            "adult_percent": {"A_adb": 85.17, "A_ceo_adb": 84.79, "B_adb": 85.68,
                              "B_ceo_adb": 85.27, "paper_min": 96.20, "paper_max": 97.01},
        })

    def test_duplicate_or_mislabelled_run_fails(self):
        row = self.rows[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            checks.Scores([row, row])
        receipt = self.german["inputs"]["ADB"]["2000"]
        fit = self.runs[receipt["fit_run_id"]]
        pred = self.runs[receipt["prediction_run_id"]]
        for change in ({"stage": "fit"}, {"split_seed": "2001"}, {"system": "NN"},
                       {"prediction_seed": "3001"}, {"repeat_id": "1"}, {"experiments": "A"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                checks.Scores([fit, {**pred, **change}]).match(receipt, "B", "german", "ADB", 2000, 1000)

    def test_blocked_postprocessor_has_no_score_or_imputed_prediction(self):
        receipt = self.german["inputs"]["CEO(ADB)"]["2002"]
        fit = self.runs[receipt["fit_run_id"]]
        pred = self.runs[receipt["prediction_run_id"]]
        args = receipt, "B", "german", "CEO(ADB)", 2002, 1000
        self.assertIsNone(checks.Scores([fit, pred]).match(*args))
        for change in ({"failed_parent_id": ""}, {"test_accuracy": "0"}, {"status": "success"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "blocked"):
                checks.Scores([fit, {**pred, **change}]).match(*args)

    def test_paired_difference_excludes_both_sides_of_unavailable_splits(self):
        def metrics(value):
            return dict.fromkeys(checks.METRICS, value)
        left = {1: metrics(.1), 2: None, 3: metrics(.2), 4: metrics(.4)}
        right = {1: None, 2: metrics(.9), 3: metrics(.3), 4: metrics(.5)}
        effects = checks._differences(left, right)
        self.assertEqual(set(effects), {3, 4})
        self.assertAlmostEqual(checks._averages(effects)["accuracy"], -.1)

    def test_swapped_split_values_fail_even_if_the_mean_is_identical(self):
        system = "CEO(ADB)"
        inputs = self.german["inputs"][system]
        series = {}
        for seed, receipt in inputs.items():
            row = self.runs[receipt["prediction_run_id"]]
            if row["status"] == "success":
                series[int(seed)] = {m: float(row["test_" + m]) for m in checks.METRICS}
        self.assertEqual(set(series), {2000, 2001, 2009})
        report = self.german["systems"][system]
        expected = mean(r["accuracy"] for r in series.values())
        series[2000], series[2001] = series[2001], series[2000]
        self.assertEqual(mean(r["accuracy"] for r in series.values()), expected)
        with self.assertRaisesRegex(ValueError, "split 2000"):
            checks._split_summary(report, series, system)


if __name__ == "__main__":
    unittest.main()
