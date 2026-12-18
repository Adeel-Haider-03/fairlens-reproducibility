import unittest
from dataclasses import fields

import numpy as np

from research.policies import SystemResult, ValidationOutput, choose_guard, choose_legacy_adaptive


def result(name="candidate", n=200, labels=None, y=None, groups=None):
    y = np.tile([0, 1], n // 2) if y is None else np.asarray(y)
    groups = np.repeat([0, 1], n // 2) if groups is None else np.asarray(groups)
    labels = y.copy() if labels is None else np.asarray(labels)
    return SystemResult(name, "success", ValidationOutput(
        np.array([f"row-{i}" for i in range(n)]), y, groups, labels,
        np.where(labels, .8, .2), "outcome_probability"))


class PolicyTests(unittest.TestCase):
    def test_off_preserves_failure_and_does_not_inspect_fallback(self):
        failed = SystemResult("raw-failed", "failed", failure={"message": "invalid mixing"})
        selected = choose_guard(failed, object(), "off")
        self.assertEqual((selected.status, selected.selected_run_id), ("failed", "raw-failed"))
        self.assertFalse(selected.diagnostics["fallback_consulted"])
        self.assertEqual(selected.diagnostics["source_run_ids"], {"candidate": "raw-failed"})

    def test_zero_keeps_quality_checks_and_records_every_failure(self):
        candidate = result(labels=np.zeros(200, dtype=int), y=np.r_[np.zeros(40), np.ones(160)])
        fallback = result("fallback", y=candidate.validation.y_true)
        self.assertEqual(choose_guard(candidate, fallback, "off").selected_run_id, "candidate")
        decision = choose_guard(candidate, fallback, 0)
        self.assertEqual(decision.selected_run_id, "fallback")
        self.assertEqual(set(decision.diagnostics["triggers"]),
                         {"accuracy", "balanced_accuracy", "prediction_positive_rate"})
        self.assertFalse(decision.diagnostics["gates"]["support"]["enabled"])

    def test_support_thresholds_are_inclusive(self):
        for threshold in (25, 50, 100):
            for minimum in (threshold - 1, threshold):
                with self.subTest(threshold=threshold, minimum=minimum):
                    groups = np.r_[np.zeros(minimum), np.ones(300 - minimum)]
                    candidate, fallback = result(n=300, groups=groups), result("fallback", n=300, groups=groups)
                    decision = choose_guard(candidate, fallback, threshold)
                    self.assertEqual(decision.selected_run_id, "candidate" if minimum == threshold else "fallback")

    def test_positive_rate_bounds_are_inclusive(self):
        for positives in (1, 2, 98, 99):
            y = np.r_[np.ones(positives), np.zeros(100 - positives)]
            candidate, fallback = result(n=100, y=y), result("fallback", n=100, y=y)
            decision = choose_guard(candidate, fallback, 0)
            self.assertEqual(decision.selected_run_id, "candidate" if positives in (2, 98) else "fallback")

    def test_balanced_accuracy_boundary_and_majority_equality(self):
        # Balanced labels; 55/100 in each class correctly predicted.
        y = np.r_[np.zeros(100), np.ones(100)]
        labels = np.r_[np.zeros(55), np.ones(45), np.ones(55), np.zeros(45)]
        candidate, fallback = result(labels=labels, y=y), result("fallback", y=y)
        decision = choose_guard(candidate, fallback, 0)
        self.assertEqual(decision.selected_run_id, "candidate")
        self.assertEqual(decision.diagnostics["gates"]["balanced_accuracy"]["value"], .55)
        # Accuracy equals the majority baseline, but balanced accuracy exceeds .55.
        y = np.r_[np.zeros(40), np.ones(160)]
        labels = np.r_[np.zeros(20), np.ones(20), np.ones(140), np.zeros(20)]
        decision = choose_guard(result(labels=labels, y=y), result("fallback", y=y), 0)
        self.assertTrue(decision.diagnostics["gates"]["accuracy"]["passed"])
        self.assertEqual(decision.selected_run_id, "candidate")

    def test_failed_fallback_matters_only_when_selected(self):
        failed = SystemResult("fallback", "failed", failure="recorded failure")
        self.assertEqual(choose_guard(result(), failed, 50).status, "success")
        decision = choose_guard(result(labels=np.zeros(200)), failed, 50)
        self.assertEqual((decision.status, decision.selected_run_id), ("failed", "fallback"))
        self.assertEqual(decision.diagnostics["selected_failure"], "recorded failure")

    def test_failed_candidate_selects_fallback_without_hiding_failure(self):
        candidate = SystemResult("candidate", "failed", failure={"mix_rate": 2})
        decision = choose_guard(candidate, result("fallback"), 50)
        self.assertEqual(decision.selected_run_id, "fallback")
        self.assertEqual(decision.diagnostics["candidate_failure"], {"mix_rate": 2})
        self.assertIn("candidate_failed", decision.diagnostics["triggers"])

    def test_alignment_is_exact_for_ids_labels_and_groups(self):
        for field in ("sample_ids", "y_true", "groups"):
            good = result("fallback")
            values = {f.name: getattr(good.validation, f.name).copy()
                      if isinstance(getattr(good.validation, f.name), np.ndarray)
                      else getattr(good.validation, f.name) for f in fields(ValidationOutput)}
            if field == "sample_ids":
                values[field] = values[field][::-1]
            else:
                values[field][0] = 1 - values[field][0]
            bad = SystemResult("fallback", "success", ValidationOutput(**values))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "alignment differs"):
                choose_guard(result(), bad, 50)

    def test_undefined_balanced_accuracy_rejects(self):
        candidate = result(y=np.zeros(200), labels=np.tile([0, 1], 100))
        decision = choose_guard(candidate, result("fallback", y=np.zeros(200)), 0)
        gate = decision.diagnostics["gates"]["balanced_accuracy"]
        self.assertIsNone(gate["value"])
        self.assertFalse(gate["passed"])
        self.assertIsNotNone(gate["reason"])

    def test_validation_boundary_excludes_test_data_and_copies_inputs(self):
        self.assertFalse(any("test" in f.name for f in fields(ValidationOutput)))
        labels = np.tile([0, 1], 100)
        candidate = result(labels=labels)
        labels[:] = 0
        np.testing.assert_array_equal(candidate.validation.labels, np.tile([0, 1], 100))
        with self.assertRaises(ValueError):
            candidate.validation.labels[0] = 1
        with self.assertRaises(TypeError):
            ValidationOutput(**{f.name: getattr(candidate.validation, f.name) for f in fields(ValidationOutput)},
                             test_labels=np.ones(200))

    def test_invalid_thresholds_rejected(self):
        for threshold in (True, -1, 1, 50., "50", None):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                choose_guard(result(), result("fallback"), threshold)

    def test_adaptive_tie_order_and_failed_candidates(self):
        candidates = {cost: result(cost) for cost in ("fnr", "fpr", "weighted")}
        self.assertEqual(choose_legacy_adaptive(candidates, result("fallback")).selected_run_id, "fnr")
        candidates["fnr"] = SystemResult("fnr", "failed", failure="raw failure")
        decision = choose_legacy_adaptive(candidates, result("fallback"))
        self.assertEqual(decision.selected_run_id, "fpr")
        self.assertEqual(decision.diagnostics["candidate_evaluations"]["fnr"]["failure"], "raw failure")

    def test_adaptive_uses_rounded_spd_before_tie_breaking(self):
        n = 100000
        y = np.tile([0, 1], n // 2)
        labels = y.copy()
        labels[1] = 0  # SPD=-1/50000; rounded to four decimal places is zero.
        candidates = {"fnr": result("fnr", n=n, labels=labels),
                      "fpr": result("fpr", n=n), "weighted": result("weighted", n=n)}
        decision = choose_legacy_adaptive(candidates, result("fallback", n=n))
        self.assertEqual(decision.selected_run_id, "fnr")
        self.assertNotEqual(decision.diagnostics["candidate_evaluations"]["fnr"]["spd"], 0)
        self.assertEqual(decision.diagnostics["candidate_evaluations"]["fnr"]["selection_abs_spd"], 0)

    def test_adaptive_support_and_quality_filters(self):
        groups = np.r_[np.zeros(49), np.ones(151)]
        candidates = {cost: result(cost, groups=groups) for cost in ("fnr", "fpr", "weighted")}
        decision = choose_legacy_adaptive(candidates, result("fallback", groups=groups))
        self.assertEqual(decision.selected_run_id, "fallback")
        self.assertEqual(decision.diagnostics["triggers"], ["support"])
        candidates = {cost: result(cost, labels=np.zeros(200)) for cost in ("fnr", "fpr", "weighted")}
        decision = choose_legacy_adaptive(candidates, SystemResult("fallback", "failed"))
        self.assertEqual(decision.status, "failed")
        self.assertEqual(decision.diagnostics["triggers"], ["no_qualified_candidate"])


if __name__ == "__main__":
    unittest.main()
