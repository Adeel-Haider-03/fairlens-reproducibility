"""Exercise guard comparisons, matched-view reuse and marginal denominators."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import c1_overview, c7_predictions as reader, paired_statistics, reproduce
from tests.test_reproduce_c1 import TRUTH, run
from tests.test_reproduce_c5 import SEEDS, receipt


def guard_pairs(store, datasets, tags=None):
    candidate, fallback = reader.CANDIDATE, reader.FALLBACK
    sources = {
        candidate: [receipt(candidate, seed, seed != 1029) for seed in SEEDS],
        fallback: [receipt(fallback, seed, True) for seed in SEEDS],
    }
    for items in sources.values():
        for item in items:
            if item["prediction_status"] != "completed":
                item["fit_failure_class"] = "numerical"
    for dataset in datasets:
        for tag in tags or reader.C7_ARMS:
            guard, comparator = reader.C7_ARMS[tag]
            threshold = int(tag.split("-")[1])
            decisions, left, right = [], [], []
            for i, seed in enumerate(SEEDS):
                source_ok = seed != 1029
                role = "candidate" if threshold <= 38 and i < 22 else "fallback"
                selected = candidate if role == "candidate" else fallback
                item = {"system": guard, "training_seed": seed, "prediction_status": "completed",
                        "prediction_run_id": f"{guard}-{seed}", "selected_role": role, "selected_status": "success",
                        "candidate_status": "success" if source_ok else "failed", "fallback_status": "success",
                        "triggers": [] if role == "candidate" else ["support" if threshold > 38 else "accuracy"],
                        "gates": {"support": {"value": 38, "passed": threshold <= 38}}}
                for prefix, name in (("candidate", candidate), ("fallback", fallback), ("selected", selected)):
                    for field in ("node_id", "run_id"):
                        item[f"{prefix}_{field}"] = sources[name][i][f"prediction_{field}"]
                decisions.append(item)
                left.append(run(guard, seed, np.zeros(4) if selected == candidate else TRUTH))
                if comparator == fallback or source_ok:
                    right.append(replace(run(comparator, seed, np.zeros(4) if comparator == candidate else TRUTH),
                                         run_id=sources[comparator][i]["prediction_run_id"]))
            records = {guard: decisions, comparator: sources[comparator]}
            counts = {arm: reader.c5._counts(items) for arm, items in records.items()}
            stability = {a: {"training_seeds_observed": len(runs),
                             "distinct_score_vectors": len({r.scores.tobytes() for r in runs}),
                             "distinct_decision_vectors": len({r.decisions.astype(np.int8).tobytes() for r in runs}),
                             "training_seed_insensitivity_verified": False, "path_evidence": a, "sources": ["fixture"]}
                         for a, runs in ((guard, left), (comparator, right))}
            paired = sorted(r.block_id for r in right)
            account = {"policy": reader._policy_summary(threshold, decisions), "policy_sources": sources,
                       "arms": counts, "seed_stability": stability, "inputs": decisions + sources[comparator],
                       "paired_seeds": paired, "excluded_seeds": sorted(set(SEEDS) - set(paired)),
                       "manifest_id": "test", "gates_sha256": "test", "split_manifest_id": dataset,
                       "split_sha256": dataset, "test_rows": 4, "test_entities": 4}
            yield dataset, tag, left[::-1], right, account


class C7ReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(reader, "iter_c7_pairs", side_effect=guard_pairs))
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

    def test_all_thresholds_reuse_only_matching_outputs_and_keep_policy_identity(self):
        with patch.object(reproduce, "matched_bootstrap_views", wraps=reproduce.matched_bootstrap_views) as inference:
            self.cli("--contrast", "C7", "--dataset", "german")
            # Two selection vectors, each against two distinct comparators.
            self.assertEqual(inference.call_count, 4)
        for tag, (guard, comparator) in reader.C7_ARMS.items():
            with self.subTest(tag=tag):
                stem = f"german-a-c7-{tag}"
                evidence, = self.directory.glob(f"{stem}-*.json")
                table = (self.directory / f"{stem}.md").read_text(encoding="utf-8")
                report = json.loads(evidence.read_bytes())
                self.assertIn(evidence.name, table)
                self.assertIn(f"--comparison {tag}", table)
                self.assertIn(f"| {guard} policy decisions | 30 | 30 | 30 | 0 | 0 |", table)
                self.assertNotIn(f"| {guard} fits", table)
                self.assertEqual((report["left"], report["right"]), (guard, comparator))
                self.assertIn("scripts/c7_predictions.py", report["report_code_sha256"])
                threshold = report["accounting"]["policy"]["threshold"]
                n = 29 if comparator == reader.CANDIDATE else 30
                self.assertEqual(report["valid_only_due_to_run_failures"], n < 30)
                self.assertEqual(report["systems"][guard]["descriptives"]["balanced_accuracy"]["completed"], 30)
                self.assertEqual(report["headline"]["balanced_accuracy"]["matched_pairs"], n)
                seeds = report["accounting"]["paired_seeds"]
                for view in report["views"].values():
                    self.assertEqual(view["matched_block_ids"], seeds)
                    self.assertEqual(view["left_run_ids"], [f"{guard}-{s}" for s in seeds])
                self.assertIn("Raw candidate failures totaled 1.", table)
                if threshold <= 25 and n == 29:
                    ba = report["headline"]["balanced_accuracy"]
                    self.assertAlmostEqual(ba["estimate"], .5 * 7/29)
                    self.assertAlmostEqual(ba["left_mean_on_valid_pairs"], 18/29)
                    self.assertAlmostEqual(report["systems"][guard]["descriptives"]["balanced_accuracy"]["mean_on_valid_runs"], 19/30)
                    self.assertEqual(set(report["matched_endpoints"]["di"]["undefined_pair_reasons"]["1000"]),
                                     {guard, comparator})
                if threshold >= 50:
                    self.assertIn("fell below the support threshold", table)
                    if n == 30:
                        fixed = report["views"]["fixed_test"]["endpoints"]["balanced_accuracy"]
                        self.assertEqual(fixed["interval"], [0., 0.])
                        self.assertNotIn("single conditional value", table)

        # Recompute each cache-hit table standalone. Hash-addressed JSON must match in its entirety.
        for t in (25, 100):
            for other in ("ceo", "rw-rf"):
                self.cli("--contrast", "C7", "--dataset", "german", "--comparison", f"guard-{t}-{other}", "--recompute")
                self.assertEqual(len(list(self.directory.glob(f"german-a-c7-guard-{t}-{other}-*.json"))), 1)
        overview = c1_overview.write_c7_overview(self.directory).read_text(encoding="utf-8")
        self.assertIn("29 / 30", overview)

    def test_same_selected_ids_with_changed_scores_force_fresh_matched_views(self):
        ds, tag, left, right, counts = next(guard_pairs(None, ("german",), ("guard-50-rw-rf",)))
        left, right = sorted(left, key=lambda r: r.block_id)[:2], right[:2]
        args = ({}, ds, reader.C7_ARMS[tag], counts)
        with patch.object(reproduce, "matched_bootstrap_views", wraps=reproduce.matched_bootstrap_views) as inference:
            first = reproduce.guard_bootstrap_views(*args, left, right)
            changed = [replace(left[0], scores=left[0].scores/2), left[1]]
            second = reproduce.guard_bootstrap_views(*args, changed, right)
            self.assertEqual(inference.call_count, 2)
        self.assertNotEqual(first["combined"]["endpoints"]["brier_score"]["estimate"],
                            second["combined"]["endpoints"]["brier_score"]["estimate"])

    def test_all_dataset_routing(self):
        with patch.object(reproduce, "reproduce_comparisons", return_value=[]) as runner, patch.object(
            c1_overview, "write_c7_overview", return_value=self.directory,
        ) as overview:
            self.cli("--all-c7")
            runner.assert_called_once_with(self.directory, self.directory, tuple(reproduce.DATASET_NAMES), (),
                                           contrast="C7", comparison=None, recompute=False)
            overview.assert_called_once_with(self.directory)
