"""C3 selection, orientation and per-comparison coverage through the publication CLI."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import paired_statistics, reproduce
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from tests.test_c3_overview import COMPARISONS
from tests.test_reproduce_c1 import TRUTH, run


def fixture_comparisons(store, datasets, comparisons=COMPARISONS):
    decisions = {"RRS-ADB": {1001: TRUTH, 1000: TRUTH},
                 "URS-ADB": {1000: 1 - TRUTH, 1001: np.zeros(4), 1002: np.ones(4)},
                 "ADB": {1000: np.ones(4), 1001: TRUTH, 1002: TRUTH}}
    seeds = set(range(1000, 1030))
    for dataset in datasets:
        for tag in comparisons:
            left, right = COMPARISONS[tag]
            paired = sorted(decisions[left].keys() & decisions[right].keys())
            arms = {}
            inputs = []
            runs = {}
            for arm in (left, right):
                runs[arm] = [run(f"{dataset}-{arm}", seed, labels) for seed, labels in decisions[arm].items()]
                completed = len(runs[arm])
                arms[arm] = {"planned": 30, "completed": completed, "failed": 0,
                             "blocked": 30 - completed, "failed_fits": 30 - completed}
                inputs.extend({"system": arm, "training_seed": s, "fit_run_id": f"{dataset}-{arm}-{s}"}
                              for s in sorted(seeds))
            counts = {"manifest_id": "manifest", "gates_sha256": "ledger", "test_rows": 4, "test_entities": 4,
                      "split_manifest_id": dataset, "split_sha256": dataset, "arms": arms, "inputs": inputs,
                      "paired_seeds": paired, "excluded_seeds": sorted(seeds - set(paired)),
                      "sampling": {"sampler_seed": 5000, "common_uniforms_sha256": dataset}}
            yield dataset, tag, runs[left], runs[right], counts


class ReproduceC3Tests(unittest.TestCase):
    def setUp(self):
        from scripts import c3_predictions

        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        registration = {"plan": {"version": "fixture"}, "snapshot": {"sha256": "fixture"}}
        self.enterContext(patch.object(reproduce, "verified_ledger", return_value=({}, registration)))
        self.enterContext(patch.object(c3_predictions, "iter_c3_pairs", side_effect=fixture_comparisons))
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))

        def bootstrap(*args, **kwargs):
            self.assertEqual((kwargs["replicates"], kwargs["seed"]), (10_000, 4000))
            return paired_statistics.bootstrap_runs(*args, **{**kwargs, "replicates": 32})

        self.enterContext(patch.object(reproduce, "bootstrap_runs", side_effect=bootstrap))

    def invoke(self, *args):
        reproduce.main([*args, "--output-dir", str(self.directory), "--from-results", str(self.directory)])

    def test_one_dataset_reports_all_three_with_their_own_pairs(self):
        self.invoke("--contrast", "C3", "--dataset", "german")
        expected = {"rrs-urs": (.75, 2), "rrs-adb": (.25, 2), "urs-adb": (-.5, 3)}
        self.assertEqual(len(list(self.directory.glob("*.md"))), 3)
        for tag, (left, right) in COMPARISONS.items():
            stem = f"german-a-c3-{tag}"
            evidence, = self.directory.glob(f"{stem}-*.json")
            report = json.loads(evidence.read_bytes())
            self.assertEqual((report["contrast"], report["family"], report["left"], report["right"]),
                             ("C3", tag, left, right))
            headline = report["headline"]["balanced_accuracy"]
            self.assertEqual((headline["estimate"], headline["matched_pairs"]), expected[tag])
            arm_means = {"rrs-urs": (1., .25), "rrs-adb": (1., .75), "urs-adb": (1/3, 5/6)}
            self.assertAlmostEqual(headline["left_mean_on_valid_pairs"], arm_means[tag][0])
            self.assertAlmostEqual(headline["right_mean_on_valid_pairs"], arm_means[tag][1])
            self.assertTrue(report["valid_only_due_to_run_failures"])
            self.assertEqual(set(report["systems"]), {left, right})
            for view in report["views"].values():
                self.assertEqual(view["matched_block_ids"], report["accounting"]["paired_seeds"])
                self.assertEqual(set(view["endpoints"]), set(ALL_ENDPOINTS))
            table = (self.directory / f"{stem}.md").read_text(encoding="utf-8")
            self.assertIn(evidence.name, table)
            self.assertIn(f"--comparison {tag}", table)
        with patch.object(reproduce, "analyze", side_effect=AssertionError("Recalculated a bound comparison")):
            self.invoke("--contrast", "C3", "--dataset", "german")

    def test_single_comparison_and_all_dataset_modes(self):
        self.invoke("--contrast", "C3", "--dataset", "adult", "--comparison", "rrs-urs")
        self.assertEqual([p.name for p in self.directory.glob("*.md")], ["adult-a-c3-rrs-urs.md"])
        self.invoke("--all-c3")
        self.assertEqual(len(list(self.directory.glob("*-a-c3-*.md"))), 12)
        self.assertTrue((self.directory / "experiment-a-c3.md").is_file())
        for options in (("--contrast", "C1", "--comparison", "rrs-urs"), ("--all-c3", "--dataset", "adult"),
                        ("--contrast", "C3", "--family", "RF")):
            with self.subTest(options=options), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.invoke(*options)
            self.assertEqual(error.exception.code, 2)
