"""Check F1 against the registered estimator, including missing seeds and exact ties."""
import csv
import json
import unittest
from fractions import Fraction
from io import StringIO
from statistics import mean
from unittest.mock import patch

import numpy as np

from scripts import experiment_a_f1 as f, f1_tables as tables, paired_statistics as stats


def run(name, seed, mistakes, clustered):
    truth = np.repeat([0, 1, 0, 1], 3)
    decisions = truth.copy()
    decisions[mistakes] = 1 - decisions[mistakes]
    entities = [0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] if clustered else None
    return stats.PredictionRun(run_id=f"{name}-{seed}", block_id=seed, entity_ids=entities,
                               observation_ids=[7, 2, 1, 3, 4, 5, 8, 9, 11, 6, 10, 0],
                               groups=np.repeat([0, 1], 6), y_true=truth, decisions=decisions)


class CombinedReplayTests(unittest.TestCase):
    def _fixture(self, clustered):
        left = [run("L", s, [0, 1], clustered) for s in (1000, 1001, 1002)]
        right = [run("R", 1000, [9], clustered), run("R", 1002, [0, 1], clustered)]
        check = f.CombinedCheck()
        check.add("L", left)
        check.add("R", right)
        with patch.object(stats, "verify_if_frozen"):
            expected = stats.bootstrap_runs([left[0], left[2]], right, pairing="matched", view="combined",
                                            replicates=137, seed=4000, endpoints=(f.BA, f.GAP))
        row = {"contrast": "C1", "tag": "test", "left": "L", "right": "R", "paired_seeds": [1000, 1002],
               "test_resampling": {"combined": expected["test_resampling"]},
               "endpoints": {k: {"combined": v} for k, v in expected["endpoints"].items()}}
        return check, row

    def test_batched_replay_matches_registered_row_and_cluster_draws(self):
        for clustered in (False, True):
            with self.subTest(clustered=clustered):
                check, row = self._fixture(clustered)
                self.assertEqual(check.check([row], replicates=137, batch_size=13), 2)

    def test_changed_population_and_limits_are_rejected(self):
        check, row = self._fixture(True)
        row["test_resampling"]["combined"]["observation_count"] += 1
        with self.assertRaisesRegex(ValueError, "population"):
            check.check([row], replicates=137)
        check, row = self._fixture(False)
        row["endpoints"][f.GAP]["combined"]["interval"] = [-1., 1.]
        with self.assertRaisesRegex(ValueError, "interval replay"):
            check.check([row], replicates=137)

    def test_same_arm_seed_cannot_change_decisions(self):
        check, _ = self._fixture(False)
        with self.assertRaisesRegex(ValueError, "inconsistent F1 decisions"):
            check.add("L", [run("L", 1000, [3], False)])


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        verify = patch.object(stats, "verify_if_frozen")
        verify.start()
        self.addCleanup(verify.stop)

    def _fixture(self):
        # Equal rational BA on the German test set can differ in binary64 subtraction.
        a = {1000: .75, 1002: .25, 1005: (133/140 + 21/60)/2}
        b = {1000: .5, 1002: .5, 1005: (126/140 + 24/60)/2}
        header = {"estimate": mean(a[s] - b[s] for s in a), "matched_pairs": 3, "metric_valid_pairs": 3,
                  "undefined_pair_reasons": {}, "left_mean_on_valid_pairs": mean(a.values()),
                  "right_mean_on_valid_pairs": mean(b.values())}
        boot = stats.bootstrap_scalar_runs(a, b, pairing="matched")
        keys = ("estimate", "interval", "valid_only_interval", "valid_replicates", "undefined_replicates")
        report = {"contrast": "C3", "family": "urs-adb", "headline": {f.BA: header},
                  "matched_endpoints": {f.BA: header},
                  "views": {v: {"endpoints": {f.BA: {k: boot[k] for k in keys}}} for v in f.VIEWS}}
        reference = {"endpoints": {f.BA: {"block_values": {"2000": .25}}}}

        def arm(values, exact=False):
            return {s: {f.BA: Fraction(v).limit_denominator() if exact else v} for s, v in values.items()}

        return [f.BA, list(a), arm(a), arm(b), arm(a, True), arm(b, True), report, reference, None]

    def test_preserves_evaluator_values_but_counts_rational_ties(self):
        e = f._endpoint(*self._fixture())
        self.assertLess(e["block_values"][1005], 0)
        self.assertEqual(e["direction"][1005], 0)
        self.assertEqual((e["negative"], e["ties"], e["positive"]), (1, 1, 1))
        self.assertIsNone(e["block_values"][1001])
        self.assertIsNone(e["direction"][1001])

    def test_cross_experiment_overlap_and_fixed_interval_are_checked(self):
        args = self._fixture()
        args[-2]["endpoints"][f.BA]["block_values"]["2000"] = -.25
        with self.assertRaisesRegex(ValueError, "A or B"):
            f._endpoint(*args)
        args = self._fixture()
        args[-3]["views"]["fixed_test"]["endpoints"][f.BA]["interval"] = [0., 0.]
        with self.assertRaisesRegex(ValueError, "fixed_test"):
            f._endpoint(*args)

    def test_missing_or_varying_results_cannot_be_marked_fixed(self):
        args = self._fixture()
        args[-1] = "invariant paths"
        with self.assertRaisesRegex(ValueError, "varied or was incomplete"):
            f._endpoint(*args)

    def test_one_or_no_pair_has_no_bootstrap_interval(self):
        for paired in ([], [1000]):
            args = self._fixture()
            args[1] = paired
            args[-3]["headline"][f.BA].update(estimate=.25 if paired else None, matched_pairs=len(paired),
                                              metric_valid_pairs=len(paired), left_mean_on_valid_pairs=.75 if paired else None,
                                              right_mean_on_valid_pairs=.5 if paired else None)
            args[-2]["endpoints"][f.BA]["block_values"]["2000"] = .25 if paired else None
            e = f._endpoint(*args)
            self.assertIsNone(e["sample_sd"])
            self.assertIsNone(e["combined"]["interval"])
            self.assertEqual(e["fixed_test"]["valid_replicates"], 0)

    def test_support_must_force_the_guard_to_copy_this_comparator(self):
        inputs = [{"system": "G", "training_seed": s, "validation_group_counts": {"0": 38, "1": 162},
                   "selected_role": "fallback", "selected_run_id": str(s)} for s in f.SEEDS]
        inputs += [{"system": "R", "training_seed": s, "prediction_run_id": str(s)} for s in f.SEEDS]
        policy = {"threshold": 50, "structural_support_rejection": True, "fallback": "R"}
        report = {"accounting": {"policy": policy, "inputs": inputs},
                  "systems": {n: {"seed_stability": {"training_seed_insensitivity_verified": False}} for n in "GRC"}}
        self.assertIsNone(f._fixed("G", "C", report, list(f.SEEDS)))
        self.assertEqual(f._fixed("G", "R", report, list(f.SEEDS)), "forced fallback")
        policy["threshold"] = 38
        with self.assertRaisesRegex(ValueError, "guard identity"):
            f._fixed("G", "R", report, list(f.SEEDS))
        policy["threshold"] = 50
        inputs[0]["selected_run_id"] = "other"
        with self.assertRaisesRegex(ValueError, "guard identity"):
            f._fixed("G", "R", report, list(f.SEEDS))

    def test_export_preserves_seed_positions_and_zero_bounds(self):
        e = json.loads(f._content(f._endpoint(*self._fixture())))
        row = {"contrast": "C3", "tag": "urs-adb", "left": "L", "right": "R",
               "verified_fixed": False, "fixed_reason": None, "valid_only_due_to_run_failures": True,
               "source": {"file": "prior.json", "sha256": "x"}, "paired_seeds": [1000, 1002, 1005],
               "endpoints": {f.BA: e, f.GAP: e}, "excluded": {s: "failed" for s in f.SEEDS if s not in (1000, 1002, 1005)}}
        content = tables._tsv({"demo": {"comparisons": [row]}})
        ba, gap = csv.DictReader(StringIO(content), delimiter="\t")
        self.assertEqual([ba[str(s)] for s in range(1000, 1003)], ["0.25", "", "-0.25"])
        self.assertEqual(json.loads(gap["exclusions"])["1001"], "failed")
        self.assertEqual(ba["zero"], "1")
        point = {v: {"interval": [0., 0.]} for v in f.VIEWS}
        self.assertEqual(tables._bounds(row, point, "fixed_test"), [0., 0.])
        row["verified_fixed"] = True
        self.assertIsNone(tables._bounds(row, point, "fixed_test"))
        self.assertEqual(tables._bounds(row, point, "combined"), [0., 0.])


if __name__ == "__main__":
    unittest.main()
