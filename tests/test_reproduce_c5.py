"""Report C5 verified parent pairs, score semantics and failures through the CLI."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import c1_overview, c5_predictions, paired_statistics, reproduce
from tests.test_reproduce_c1 import TRUTH, run


PARENTS = ("B-LR", "RW-LR", "B-RF", "RW-RF", "NN", "ADB")
ARMS = {f"{method.lower()}-{parent.lower()}": (f"{method}({parent})", parent)
        for method in ("CEO", "TO") for parent in PARENTS}
SEEDS = tuple(range(1000, 1030))
FAILURE = "CEO fitted invalid mixing probabilities/base rates"


def receipt(arm, seed, completed):
    fields = {"system": arm, "training_seed": seed, "prediction_status": "completed" if completed else "blocked"}
    for field in ("fit_node_id", "fit_run_id", "prediction_node_id", "prediction_run_id"):
        fields[field] = f"{arm}-{seed}-{field}"
    if not completed:
        fields["root_failure"] = {"node_id": fields["fit_node_id"], "run_id": fields["fit_run_id"],
                                  "stage": "postprocess_fit", "message": FAILURE, "exception_type": "ValueError",
                                  "failure_sha256": "failure"}
    return fields


def fixture_pairs(store, datasets, tags=None):
    for dataset in datasets:
        for tag in tags or ARMS:
            child, parent = ARMS[tag]
            n = {"ceo-b-rf": 0, "ceo-nn": 1, "ceo-rw-rf": 2}.get(tag, 30)
            groups, counts, stability, inputs = [], {}, {}, []
            for arm, completed in ((child, n), (parent, 30)):
                runs = [run(arm, seed, TRUTH if arm == parent else 1 - TRUTH) for seed in SEEDS[:completed]]
                if arm.startswith("TO("):
                    runs = [replace(r, score_semantics="decision_probability") for r in runs]
                groups.append(runs)
                counts[arm] = {"planned": 30, "attempted": completed, "completed": completed, "failed": 0,
                               "failed_fits": 30 - completed, "blocked_fits": 0, "blocked": 30 - completed}
                stability[arm] = {"training_seeds_observed": completed, "distinct_score_vectors": int(completed > 0),
                                  "distinct_decision_vectors": int(completed > 0),
                                  "training_seed_insensitivity_verified": parent.endswith("-LR") and completed == 30,
                                  "path_evidence": f"Verified fit and fixed-p0 path for {arm}", "sources": ["fixture"]}
                for i, seed in enumerate(SEEDS):
                    item = receipt(arm, seed, i < completed)
                    if arm == child:
                        item.update({"parent_" + key: value for key, value in receipt(parent, seed, True).items()
                                     if key.endswith("_id")})
                    inputs.append(item)
            accounting = {"inputs": inputs, "seed_stability": stability, "arms": counts,
                          "paired_seeds": list(SEEDS[:n]), "excluded_seeds": list(SEEDS[n:]),
                          "manifest_id": "manifest", "gates_sha256": "ledger", "split_manifest_id": dataset,
                          "split_sha256": dataset, "test_rows": 4, "test_entities": 4}
            yield dataset, tag, *groups, accounting


class C5ReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.reader = self.enterContext(patch.object(c5_predictions, "iter_c5_pairs", side_effect=fixture_pairs))
        registration = {"plan": {"version": "fixture"}, "snapshot": {"sha256": "fixture"}}
        self.enterContext(patch.object(reproduce, "verified_ledger", return_value=({}, registration)))
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))
        self.enterContext(patch.object(c1_overview, "DATASET_NAMES", {"german": "German Credit"}))

        def fixture_bootstrap(*args, **kwargs):
            self.assertEqual((kwargs["replicates"], kwargs["seed"]), (10_000, 4000))
            return paired_statistics.bootstrap_runs(*args, **{**kwargs, "replicates": 16})

        self.enterContext(patch.object(reproduce, "bootstrap_runs", side_effect=fixture_bootstrap))

    def cli(self, *args):
        reproduce.main([*args, "--output-dir", str(self.directory), "--from-results", str(self.directory)])

    def test_twelve_comparisons_failure_reasons_and_lineage_in_overview(self):
        self.cli("--contrast", "C5", "--dataset", "german")
        for tag, (child, parent) in ARMS.items():
            with self.subTest(tag=tag):
                stem = f"german-a-c5-{tag}"
                table = (self.directory / f"{stem}.md").read_text(encoding="utf-8")
                evidence, = self.directory.glob(f"{stem}-*.json")
                self.assertIn(evidence.name, table)
                self.assertIn(f"--comparison {tag}", table)
                report = json.loads(evidence.read_bytes())
                self.assertEqual((report["contrast"], report["left"], report["right"]), ("C5", child, parent))
                for helper in ("scripts/c3_predictions.py", "scripts/c4_predictions.py", "scripts/c5_predictions.py",
                               "scripts/campaign_predictions.py", "scripts/review_split_inputs.py"):
                    self.assertIn(helper, report["report_code_sha256"])
                expected_semantics = "decision_probability" if tag.startswith("to-") else "outcome_probability"
                self.assertEqual(report["systems"][child]["score_semantics"], expected_semantics)
                self.assertEqual(report["systems"][parent]["score_semantics"], "outcome_probability")
                completed = len(report["accounting"]["paired_seeds"])
                self.assertEqual(report["valid_only_due_to_run_failures"], completed < 30)
                self.assertEqual(report["systems"][parent]["descriptives"]["balanced_accuracy"]["completed"], 30)
                self.assertEqual("single conditional value" in table, parent.endswith("-LR"))
                ba = report["headline"]["balanced_accuracy"]
                self.assertEqual(ba["metric_valid_pairs"], completed)
                if completed:
                    self.assertEqual(ba["estimate"], -1.)
                if completed >= 2:
                    brier = report["matched_endpoints"]["group_0.brier_score"]
                    self.assertEqual(brier["metric_valid_pairs"], 0 if tag.startswith("to-") else completed)
                    self.assertEqual(set(report["views"]), {"combined", "fixed_test"})
                else:
                    self.assertEqual(report["views"], {})
                    if completed == 0:
                        self.assertIsNone(ba["estimate"])
                        self.assertIn(FAILURE, report["unavailable_reason"])
                        self.assertIn("30 failed postprocessor fit attempts", table)
                        self.assertIn("| CEO(B-RF) predictions | 30 | 0 | 0 | 0 | 30 |", table)
                        self.assertIn("| CEO(B-RF) fits | 30 | 30 | 0 | 30 | 0 |", table)
                        self.assertNotIn("| Endpoint |", table)
                    else:
                        self.assertIn("single matched pair", table)
        overview = c1_overview.write_c5_overview(self.directory)
        content = overview.read_text(encoding="utf-8")
        self.assertIn("2 / 30 (valid-only)", content)
        self.assertIn("0 / 30 (none evaluable)", content)

        stem = "german-a-c5-ceo-b-rf"
        evidence, = self.directory.glob(f"{stem}-*.json")
        report = json.loads(evidence.read_bytes())
        report["accounting"]["inputs"][0]["parent_prediction_run_id"] = "a-different-parent"
        raw = json.dumps(report).encode("utf-8")
        replacement = self.directory / f"{stem}-{hashlib.sha256(raw).hexdigest()[:16]}.json"
        replacement.write_bytes(raw)
        (self.directory / f"{stem}.md").write_text(f"[Evidence]({replacement.name})")
        with self.assertRaisesRegex(ValueError, "different parent"):
            c1_overview.write_c5_overview(self.directory)

    def test_all_datasets_and_tag_validation(self):
        with patch.object(reproduce, "reproduce_comparisons", return_value=[]) as runner, patch.object(
            c1_overview, "write_c5_overview", return_value=self.directory,
        ) as overview:
            self.cli("--all-c5")
            runner.assert_called_once_with(self.directory, self.directory, tuple(reproduce.DATASET_NAMES), (),
                                           contrast="C5", comparison=None, recompute=False)
            overview.assert_called_once_with(self.directory)
        for args in (("--contrast", "C5", "--comparison", "eg-lr-rw"), ("--all-c5", "--dataset", "adult")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.cli(*args)
            self.assertEqual(error.exception.code, 2)
