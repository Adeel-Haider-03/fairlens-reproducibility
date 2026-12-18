"""Exercise the shared-parent C6 reader, report and overview on saved-run fixtures."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import c1_overview, c5_predictions, paired_statistics, reproduce
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from tests.test_reproduce_c1 import TRUTH, run
from tests.test_reproduce_c5 import FAILURE, PARENTS, fixture_pairs


def c5_inputs(store, datasets, tags):
    for dataset, tag, children, parents, counts in fixture_pairs(store, datasets, tags):
        child, parent = c5_predictions.C5_ARMS[tag]
        for receipt in counts["inputs"]:
            complete = receipt["prediction_status"] == "completed"
            receipt["fit_status"] = "success" if complete else "failed"
            if not complete:
                receipt["fit_failure_class"] = "numerical"
            if receipt["system"] == child and complete:
                receipt["scored_validation_sha256"] = f"val-{parent}-{receipt['training_seed']}"
        if tag in ("to-rw-rf", "ceo-rw-rf"):
            # Matched differences +1, -1. The unmatched TO seeds all have BA 1.
            modified = []
            for r in children:
                correct = (r.block_id == 1000) == (tag == "ceo-rw-rf")
                replacement = run(child, r.block_id, TRUTH if correct else 1 - TRUTH)
                modified.append(replace(replacement, score_semantics=r.score_semantics))
            children = list(reversed(modified))
            counts["seed_stability"][child].update(distinct_score_vectors=2, distinct_decision_vectors=2)
        parents, children = ([replace(r, run_id=f"{arm}-{r.block_id}-prediction_run_id") for r in group]
                             for group, arm in ((parents, parent), (children, child)))
        yield dataset, tag, children, parents, counts


class C6ReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(c5_predictions, "iter_c5_pairs", side_effect=c5_inputs))
        self.enterContext(patch.object(reproduce, "verified_ledger", return_value=(
            {}, {"plan": {"version": "test"}, "snapshot": {"sha256": "test"}})))
        self.enterContext(patch.object(c1_overview, "DATASET_NAMES", {"german": "German Credit"}))
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))

        def fixture_bootstrap(*args, **kwargs):
            self.assertEqual((kwargs["replicates"], kwargs["seed"]), (10_000, 4000))
            return paired_statistics.bootstrap_runs(*args, **{**kwargs, "replicates": 32})

        self.enterContext(patch.object(reproduce, "bootstrap_runs", side_effect=fixture_bootstrap))

    def cli(self, *args):
        reproduce.main([*args, "--from-results", str(self.directory), "--output-dir", str(self.directory)])

    def test_ceo_minus_to_including_zero_one_and_partially_matched_seeds(self):
        self.cli("--contrast", "C6", "--dataset", "german")
        for parent in PARENTS:
            with self.subTest(parent=parent):
                tag = parent.lower()
                stem = f"german-a-c6-{tag}"
                evidence, = self.directory.glob(f"{stem}-*.json")
                report = json.loads(evidence.read_bytes())
                table = (self.directory / f"{stem}.md").read_text(encoding="utf-8")
                left, right = f"CEO({parent})", f"TO({parent})"
                self.assertEqual((report["contrast"], report["family"], report["left"], report["right"]),
                                 ("C6", tag, left, right))
                self.assertEqual(report["accounting"]["shared_parent"]["system"], parent)
                self.assertIn(evidence.name, table)
                self.assertIn(f"--comparison {tag}", table)
                self.assertIn("scripts/c6_predictions.py", report["report_code_sha256"])
                self.assertIn("scripts/c5_predictions.py", report["report_code_sha256"])
                self.assertEqual(report["systems"][left]["score_semantics"], "outcome_probability")
                self.assertEqual(report["systems"][right]["score_semantics"], "decision_probability")
                matched = len(report["accounting"]["paired_seeds"])
                self.assertEqual(matched, {"b-rf": 0, "nn": 1, "rw-rf": 2}.get(tag, 30))
                self.assertEqual(report["valid_only_due_to_run_failures"], matched < 30)
                if matched >= 2:
                    for view in report["views"].values():
                        self.assertEqual(view["pairing"], "matched")
                        self.assertEqual(set(view["endpoints"]), set(ALL_ENDPOINTS))
                        self.assertEqual(view["matched_block_ids"], report["accounting"]["paired_seeds"])
                        for metric in ("brier_score", "group_0.brier_score", "group_1.brier_score"):
                            self.assertIsNone(view["endpoints"][metric]["estimate"])
                            self.assertEqual(view["endpoints"][metric]["valid_replicates"], 0)
                            self.assertEqual(report["systems"][left]["descriptives"][metric]["metric_valid"], matched)
                else:
                    self.assertEqual(report["views"], {})
                    if matched == 0:
                        self.assertIn(FAILURE, report["unavailable_reason"])
                        self.assertIn("| CEO(B-RF) fits | 30 | 30 | 0 | 30 | 0 |", table)
                        self.assertIn("| TO(B-RF) predictions | 30 | 30 | 30 | 0 | 0 |", table)
                    else:
                        self.assertIn("single matched pair", table)
                self.assertEqual("single conditional value" in table, parent.endswith("-LR"))
                if tag == "rw-rf":
                    ba = report["headline"]["balanced_accuracy"]
                    self.assertEqual((ba["left_mean_on_valid_pairs"], ba["right_mean_on_valid_pairs"], ba["estimate"]),
                                     (.5, .5, 0.))
                    self.assertEqual(report["views"]["fixed_test"]["endpoints"]["balanced_accuracy"]["interval"], [-1., 1.])
                    to_mean = report["systems"][right]["descriptives"]["balanced_accuracy"]["mean_on_valid_runs"]
                    self.assertAlmostEqual(to_mean, 29/30)
        text = c1_overview.write_c6_overview(self.directory).read_text(encoding="utf-8")
        self.assertIn("2 / 30 (valid-only)", text)
        self.assertIn("0 / 30 (none evaluable)", text)
        with patch.object(reproduce, "analyze", side_effect=AssertionError("Recomputed intact C6 evidence")):
            self.cli("--contrast", "C6", "--dataset", "german", "--comparison", "rw-rf")

    def test_all_c6_and_comparison_validation(self):
        with patch.object(reproduce, "reproduce_comparisons", return_value=[]) as runner, patch.object(
            c1_overview, "write_c6_overview", return_value=self.directory,
        ) as overview:
            self.cli("--all-c6")
            runner.assert_called_once_with(self.directory, self.directory, tuple(reproduce.DATASET_NAMES), (),
                                           contrast="C6", comparison=None, recompute=False)
            overview.assert_called_once_with(self.directory)
        for args in (("--contrast", "C6", "--comparison", "ceo-rw-rf"), ("--all-c6", "--dataset", "german")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.cli(*args)
            self.assertEqual(error.exception.code, 2)
