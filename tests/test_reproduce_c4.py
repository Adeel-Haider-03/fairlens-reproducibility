"""Check C4 reporting through the publication CLI, including EG score semantics."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import c1_overview, c4_predictions, paired_statistics, reproduce
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from tests.test_reproduce_c1 import TRUTH, run


COMPARISONS = {"eg-lr-b": ("EG-LR", "B-LR"), "eg-lr-rw": ("EG-LR", "RW-LR"),
               "eg-rf-b": ("EG-RF", "B-RF"), "eg-rf-rw": ("EG-RF", "RW-RF")}


def fixture_pairs(store, datasets, tags=None):
    seeds = range(1000, 1030)
    for dataset in datasets:
        for tag in tags or COMPARISONS:
            arms = COMPARISONS[tag]
            groups, evidence = [], {}
            for arm in arms:
                eg = arm.startswith("EG-")
                # All observed RF vectors also agree here. Its training path still uses the seed.
                runs = [run(arm, seed, TRUTH if eg else 1 - TRUTH) for seed in seeds]
                if eg:
                    runs = [replace(r, score_semantics="decision_probability") for r in runs]
                evidence[arm] = {"training_seeds_observed": 30, "distinct_score_vectors": 1,
                                 "distinct_decision_vectors": 1, "training_seed_insensitivity_verified": arm.endswith("LR"),
                                 "path_evidence": f"Verified path for {arm}", "sources": [f"{arm}.py"]}
                groups.append(runs)
            inputs = [{"system": arm, "training_seed": seed, "fit_run_id": f"{dataset}-{arm}-{seed}",
                       "estimator_sha256": f"{arm.split('-')[1]}-{seed}"} for arm in arms for seed in seeds]
            counts = {"paired_seeds": list(seeds), "excluded_seeds": [], "test_rows": 4, "test_entities": 4,
                      "seed_stability": evidence, "inputs": inputs, "manifest_id": "fixture", "gates_sha256": "fixture",
                      "split_manifest_id": dataset, "split_sha256": dataset}
            yield dataset, tag, *groups, counts


class C4ReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.reader = self.enterContext(patch.object(c4_predictions, "iter_c4_pairs", side_effect=fixture_pairs))
        registration = {"plan": {"version": "fixture"}, "snapshot": {"sha256": "fixture"}}
        self.enterContext(patch.object(reproduce, "verified_ledger", return_value=({}, registration)))
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))

        def fixture_bootstrap(*args, **kwargs):
            self.assertEqual((kwargs["replicates"], kwargs["seed"]), (10_000, 4000))
            return paired_statistics.bootstrap_runs(*args, **{**kwargs, "replicates": 16})

        self.enterContext(patch.object(reproduce, "bootstrap_runs", side_effect=fixture_bootstrap))

    def cli(self, *options):
        reproduce.main([*options, "--from-results", str(self.directory), "--output-dir", str(self.directory)])

    def test_c4_endpoints_scores_and_seed_evidence(self):
        self.cli("--contrast", "C4", "--dataset", "german")
        for tag, (left, right) in COMPARISONS.items():
            with self.subTest(tag=tag):
                stem = f"german-a-c4-{tag}"
                table = (self.directory / f"{stem}.md").read_text(encoding="utf-8")
                evidence, = self.directory.glob(f"{stem}-*.json")
                report = json.loads(evidence.read_bytes())
                self.assertIn(evidence.name, table)
                self.assertIn(f"--comparison {tag}", table)
                self.assertIn(f"{left} minus {right}", table)
                self.assertEqual((report["contrast"], report["family"], report["left"], report["right"]),
                                 ("C4", tag, left, right))
                self.assertIn("scripts/c4_predictions.py", report["report_code_sha256"])
                self.assertIn("scripts/c3_predictions.py", report["report_code_sha256"])
                self.assertIn("scripts/review_split_inputs.py", report["report_code_sha256"])
                self.assertEqual(report["systems"][left]["score_semantics"], "decision_probability")
                self.assertEqual(report["systems"][right]["score_semantics"], "outcome_probability")
                for arm in (left, right):
                    self.assertEqual(report["systems"][arm]["seed_stability"], report["accounting"]["seed_stability"][arm])
                self.assertEqual("single conditional value" in table, tag.startswith("eg-lr-"))
                self.assertEqual(report["headline"]["balanced_accuracy"]["estimate"], 1.)
                for view in report["views"].values():
                    self.assertEqual(view["matched_block_ids"], list(range(1000, 1030)))
                    self.assertEqual(set(view["endpoints"]), set(ALL_ENDPOINTS))
                    for endpoint in ("brier_score", "group_0.brier_score", "group_1.brier_score"):
                        metric = view["endpoints"][endpoint]
                        self.assertIsNone(metric["estimate"])
                        self.assertEqual(metric["valid_replicates"], 0)
                        observed = report["matched_endpoints"][endpoint]
                        self.assertEqual(observed["metric_valid_pairs"], 0)
                        self.assertIn("outcome probabilities", observed["undefined_pair_reasons"]["1000"][left])
                        self.assertEqual(report["systems"][right]["descriptives"][endpoint]["metric_valid"], 30)
        with patch.object(reproduce, "analyze", side_effect=AssertionError("Recomputed bound report")):
            self.cli("--contrast", "C4", "--dataset", "german", "--comparison", "eg-rf-b")
            self.reader.assert_called_with(self.directory, ("german",), tags=("eg-rf-b",))

    def test_fixed_value_requires_matching_evidence_and_seed_invariant_path(self):
        _, tag, runs, _, counts = next(fixture_pairs(self.directory, ("german",), ("eg-lr-b",)))
        proof = counts["seed_stability"]["EG-LR"]
        for wrong in ({"path_evidence": ""}, {"sources": []}, {"distinct_score_vectors": 2}):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                reproduce.system_summary(runs, {}, tag, seed_evidence={**proof, **wrong})
        with self.assertRaises(ValueError):
            reproduce.system_summary(runs, {}, "eg-rf-b", seed_evidence=proof)

    def test_all_c4_and_invalid_comparison_routing(self):
        with patch.object(reproduce, "reproduce_comparisons", return_value=[]) as runner, patch.object(
            c1_overview, "write_c4_overview", return_value=self.directory, create=True,
        ) as overview:
            self.cli("--all-c4")
            runner.assert_called_once_with(self.directory, self.directory, tuple(reproduce.DATASET_NAMES), (),
                                           contrast="C4", comparison=None, recompute=False)
            overview.assert_called_once_with(self.directory)
        for args in (("--contrast", "C3", "--comparison", "eg-lr-b"),
                     ("--contrast", "C4", "--comparison", "rrs-urs"), ("--all-c4", "--dataset", "adult")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.cli(*args)
            self.assertEqual(error.exception.code, 2)

    def test_overview_rejects_an_unmatched_forest_seed(self):
        subset = {"german": "German Credit"}
        with patch.object(reproduce, "DATASET_NAMES", subset), patch.object(c1_overview, "DATASET_NAMES", subset):
            self.cli("--all-c4")
            path = self.directory / "experiment-a-c4.md"
            overview = path.read_text(encoding="utf-8")
            for tag in COMPARISONS:
                self.assertIn(f"(german-a-c4-{tag}.md)", overview)

            def wrong_seed(*args, **kwargs):
                for dataset, tag, left, right, accounting in fixture_pairs(*args, **kwargs):
                    if tag == "eg-rf-b":
                        accounting["inputs"][-1]["estimator_sha256"] = "unmatched-forest-seed"
                    yield dataset, tag, left, right, accounting
            self.reader.side_effect = wrong_seed
            errors = StringIO()
            with self.assertRaises(SystemExit), redirect_stderr(errors):
                self.cli("--all-c4")
            self.assertIn("estimator settings differ", errors.getvalue())
            self.assertEqual(path.read_text(encoding="utf-8"), overview)
