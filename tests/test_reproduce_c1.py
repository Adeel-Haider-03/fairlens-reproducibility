"""Regression checks for published Experiment A contrasts and seed-invariance claims."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import paired_statistics, reproduce
from scripts.bootstrap_metrics import ALL_ENDPOINTS


IDS = ["a", "b", "c", "d"]
TRUTH = np.array([0, 1, 0, 1])
GROUPS = np.array([0, 0, 1, 1])


def run(arm, seed, decisions):
    return paired_statistics.PredictionRun(
        run_id=f"{arm}-{seed}", block_id=seed, observation_ids=IDS, y_true=TRUTH, groups=GROUPS,
        decisions=decisions, scores=np.where(decisions == 1, .9, .1), score_semantics="outcome_probability",
    )


class ReproduceTests(unittest.TestCase):
    def setUp(self):
        def fixture_bootstrap(*args, **kwargs):
            self.assertEqual((kwargs["replicates"], kwargs["seed"]), (10_000, 4000))
            return paired_statistics.bootstrap_runs(*args, **{**kwargs, "replicates": 32})

        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))
        self.enterContext(patch.object(reproduce, "bootstrap_runs", side_effect=fixture_bootstrap))

    def test_report_pairs_by_seed_but_uses_unmatched_success_for_single_arm_mean(self):
        left = [run("rw", 1001, TRUTH), run("rw", 1000, np.zeros(4))]
        right = [run("b", 1000, TRUTH), run("b", 1001, TRUTH), run("b", 1002, 1 - TRUTH)]
        accounting = {"test_rows": 4, "paired_seeds": [1000, 1001], "excluded_seeds": [1002],
                      "arms": {"RW-RF": {"planned": 3, "completed": 2, "blocked": 1},
                               "B-RF": {"planned": 3, "completed": 3, "blocked": 0}}}
        registration = {"plan": {"version": "fixture"}, "snapshot": {"sha256": "fixture"}}
        self.enterContext(patch.object(reproduce, "verified_ledger", return_value=({}, registration)))
        self.enterContext(patch.object(reproduce.campaign_predictions, "iter_c1_pairs",
                                      return_value=[("german", "RF", left, right, accounting)]))
        with TemporaryDirectory() as temp:
            output = Path(temp)
            table = reproduce.reproduce(output, output)
            evidence = next(output.glob("*.json"))
            report = json.loads(evidence.read_bytes())
            self.assertIn(evidence.name, table.read_text(encoding="utf-8"))
            self.assertTrue(report["valid_only_due_to_run_failures"])
            self.assertEqual(report["headline"]["balanced_accuracy"]["estimate"], -.25)
            self.assertEqual(report["headline"]["balanced_accuracy"]["baseline_mean_on_valid_pairs"], 1.)
            self.assertAlmostEqual(
                report["systems"]["B-RF"]["views"]["fixed_test"]["endpoints"]["balanced_accuracy"]["estimate"],
                2 / 3,
            )
            metric = report["matched_endpoints"]["di"]
            self.assertEqual((metric["matched_pairs"], metric["metric_valid_pairs"]), (2, 1))
            self.assertIsNone(metric["estimate"])
            self.assertIn("0/0", metric["undefined_pair_reasons"]["1000"]["RW-RF"])
            for view in report["views"].values():
                self.assertEqual(view["matched_block_ids"], [1000, 1001])
                self.assertEqual(set(view["endpoints"]), set(ALL_ENDPOINTS))
            fixed_di = report["views"]["fixed_test"]["endpoints"]["di"]
            self.assertIsNone(fixed_di["interval"])
            self.assertEqual(fixed_di["valid_only_interval"], [0., 0.])
            self.assertGreater(fixed_di["undefined_replicates"], 0)
            with patch.object(reproduce, "analyze", side_effect=AssertionError("Unexpected recalculation")):
                self.assertEqual(reproduce.reproduce(output, output), table)
            # A changed input binding cannot reuse the earlier numerical output.
            accounting["split_manifest_id"] = "replacement"
            with patch.object(reproduce, "analyze", wraps=reproduce.analyze) as analyze:
                reproduce.reproduce(output, output)
                analyze.assert_called_once()

    def test_c2_cli_reports_adb_minus_nn_with_separate_arm_denominators(self):
        adb = [run("adb", 1001, TRUTH), run("adb", 1000, np.zeros(4))]
        nn = [run("nn", 1000, 1 - TRUTH), run("nn", 1001, TRUTH), run("nn", 1002, TRUTH)]
        counts = {"test_rows": 4, "test_entities": 4, "paired_seeds": [1000, 1001], "excluded_seeds": [1002],
                  "arms": {arm: {"planned": 3, "completed": n, "failed": 0, "blocked": 3 - n, "failed_fits": 3 - n}
                           for arm, n in (("ADB", 2), ("NN", 3))}}
        registration = {"plan": {"version": "fixture"}, "snapshot": {"sha256": "fixture"}}
        self.enterContext(patch.object(reproduce, "verified_ledger", return_value=({}, registration)))
        self.enterContext(patch.object(reproduce.campaign_predictions, "iter_c2_pairs",
                                      return_value=[("german", "NN", adb, nn, counts)]))
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            output = Path(temp)
            args = ["--contrast", "C2", "--dataset", "german", "--from-results", temp, "--output-dir", temp]
            reproduce.main(args)
            evidence, = output.glob("german-a-c2-*.json")
            report = json.loads(evidence.read_bytes())
            self.assertEqual((report["contrast"], report["left"], report["right"]), ("C2", "ADB", "NN"))
            metric = report["headline"]["balanced_accuracy"]
            self.assertEqual((metric["adb_mean_on_valid_pairs"], metric["nn_mean_on_valid_pairs"], metric["estimate"]),
                             (.75, .5, .25))
            self.assertEqual(metric["matched_pairs"], 2)
            for view in report["views"].values():
                self.assertEqual(view["matched_block_ids"], [1000, 1001])
                self.assertEqual(set(view["endpoints"]), set(ALL_ENDPOINTS))
            fixed = report["views"]["fixed_test"]["endpoints"]["balanced_accuracy"]
            self.assertEqual(fixed["interval"], [0., .5])
            self.assertEqual(set(report["matched_endpoints"]["di"]["undefined_pair_reasons"]["1000"]), {"ADB", "NN"})
            self.assertAlmostEqual(report["systems"]["NN"]["descriptives"]["balanced_accuracy"]["mean_on_valid_runs"], 2/3)
            self.assertTrue(report["valid_only_due_to_run_failures"])
            table = (output / "german-a-c2.md").read_text(encoding="utf-8")
            self.assertIn(evidence.name, table)
            self.assertIn("--contrast C2", table)
            self.assertNotIn("reweighted", table.lower())
            with patch.object(reproduce, "analyze", side_effect=AssertionError("Unexpected recalculation")):
                reproduce.main(args)

    def test_constant_seed_outputs_require_family_specific_evidence(self):
        runs = [run("equal", seed, TRUTH) for seed in range(1000, 1030)]
        observations = reproduce.observed_endpoints(runs)
        for family, verified in (("LR", True), ("LightGBM", False)):
            with self.subTest(family=family):
                report = reproduce.system_summary(runs, observations, family)
                stability = report["seed_stability"]
                self.assertEqual(stability["training_seed_insensitivity_verified"], verified)
                self.assertEqual(stability["distinct_score_vectors"], 1)
                self.assertEqual(stability["distinct_decision_vectors"], 1)
                self.assertEqual(report["descriptives"]["balanced_accuracy"]["sample_sd"], 0.)
                self.assertEqual(set(report["views"]["fixed_test"]["endpoints"]), set(ALL_ENDPOINTS))
                self.assertEqual(set(report["views"]["combined"]["endpoints"]), set(reproduce.HEADLINES))
