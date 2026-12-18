"""Experiment A parent probability diagnostics and reporting checks."""
import csv
from dataclasses import replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import calibration_a as c, calibration_tables as tables, paired_statistics as stats


def fixture(seed=1000):
    return stats.PredictionRun(run_id="pred", block_id=seed, observation_ids=np.arange(5),
                               y_true=np.array([0, 1, 0, 1, 0]), groups=np.array([0, 0, 0, 1, 1]),
                               decisions=np.array([0, 0, 1, 1, 0]), scores=np.array([.01, .09, .6, 1., 0.]),
                               score_semantics="outcome_probability")


def records(*, fixed=False):
    items, data = {}, {}
    for j, s in enumerate(c.SEEDS):
        items[s] = {"prediction_run_id": f"id{(j*13)%30:02d}"}
        metrics = {"n": 40, "favorable": 20, "mean_score": .6, "observed_rate": .5,
                   "score_minus_rate": .1, "brier_score": .25 if fixed else j**2/1000}
        data[s] = {"partitions": {"validation": {"1": metrics}}}
    return items, data


class GroupCalibrationTests(unittest.TestCase):
    def test_binary_boundaries_are_left_closed_including_exact_tenths(self):
        for j in range(1, 10):
            edge = j / 10
            scores = [np.nextafter(edge, 0.), edge, np.nextafter(edge, 1.)]
            result = c.bins(scores, [1, 1, 0])
            self.assertEqual(len(result), 10)
            self.assertEqual(result[j-1]["n"], 1)
            self.assertEqual(result[j]["n"], 2)
            self.assertEqual(result[j]["observed_rate"], .5)
            self.assertEqual(result[j]["lower"], edge)
            self.assertEqual(result[j-1]["upper"], edge)

    def test_zero_and_one_included_but_empty_bins_unavailable(self):
        cells = c.bins([0., .05, .94, 1.], [0, 0, 1, 0])
        self.assertEqual([b["n"] for b in cells], [2] + [0]*8 + [2])
        self.assertAlmostEqual(cells[0]["mean_score"], .025)
        self.assertEqual(cells[0]["observed_rate"], 0.)
        self.assertAlmostEqual(cells[-1]["mean_score"], .97)
        for k in ("mean_score", "observed_rate", "score_minus_rate"):
            self.assertIsNone(cells[1][k])
        self.assertEqual(cells[1]["favorable"], 0)

    def test_reject_invalid_probabilities_and_misalignment(self):
        for scores, y in (([-.1], [0]), ([1.01], [1]), ([np.nan], [1]), ([0], [2]),
                          ([0, 1], [1]), ([[1]], [[0]])):
            with self.assertRaises(ValueError):
                c.bins(scores, y)
        for semantic in ("decision_probability", "ranking_score", None):
            with self.assertRaisesRegex(ValueError, "probabilities"):
                c.evaluate(replace(fixture(), score_semantics=semantic))

    def test_brier_uses_original_unrounded_scores_before_binning(self):
        result = c.evaluate(fixture())
        g = result["0"]
        self.assertEqual((g["n"], g["favorable"]), (3, 1))
        self.assertAlmostEqual(g["brier_score"], (.01**2 + .91**2 + .6**2)/3)
        self.assertAlmostEqual(g["score_minus_rate"], -.1)
        self.assertEqual(g["bins"][0]["n"], 2)
        self.assertEqual(g["bins"][6]["n"], 1)
        self.assertEqual(result["1"]["brier_score"], 0.)
        self.assertNotIn("bins", c.evaluate(fixture(1001))["0"])

    def test_missing_group_does_not_become_perfect_calibration(self):
        with self.assertRaisesRegex(ValueError, "population"):
            c.evaluate(replace(fixture(), groups=np.zeros(5, dtype=int)))

    def test_wrong_scored_partition_digest_is_rejected(self):
        run = fixture()
        parts = dict.fromkeys(c.PARTS, run)
        digest = c.c5_predictions._scored_validation_hash(run.scores, run.y_true, run.groups)
        ids = dict(fit_run_id="fit", prediction_run_id="pred", fit_node_id="a", prediction_node_id="b")
        parent = dict(system="B-RF", training_seed=1000, prediction_seed=3000, split_seed=2000,
                      prediction_status="completed", scored_validation_sha256=digest, scored_test_sha256=digest, **ids)
        child = dict(system="CEO(B-RF)", training_seed=1000, prediction_seed=3000, split_seed=2000,
                     fit_run_id="failed", prediction_run_id="blocked", fit_status="failed", prediction_status="blocked",
                     root_failure={"run_id": "failed"}, **{"parent_" + k: v for k, v in ids.items()})
        attempts = set()
        c._check_trial("B-RF", 1000, parent, child, parts, parts, attempts)
        self.assertEqual(len(attempts), 4)
        with self.assertRaisesRegex(ValueError, "score digest"):
            c._check_trial("B-RF", 1000, parent | {"scored_test_sha256": "swapped"}, child, parts, parts, set())
        with self.assertRaisesRegex(ValueError, "parent"):
            c._check_trial("B-RF", 1000, parent, child | {"parent_fit_run_id": "other"}, parts, parts, set())

    @patch.object(stats, "verify_if_frozen")
    def test_bootstrap_uses_run_order_from_c5(self, _):
        items, data = records()
        s = c.summarize(data, items, "validation", "1", False)
        values = {items[k]["prediction_run_id"]: v["partitions"]["validation"]["1"]["brier_score"]
                  for k, v in data.items()}
        ref = stats.bootstrap_scalar_runs(values, pairing="single")
        self.assertEqual(s["bootstrap"], ref)
        self.assertEqual(s["interval"], ref["interval"])
        self.assertEqual(s["descriptives"]["metric_valid"], 30)
        with self.assertRaisesRegex(ValueError, "fixed path"):
            c.summarize(data, items, "validation", "1", True)
        data[1029]["partitions"]["validation"]["1"]["n"] = 41
        with self.assertRaisesRegex(ValueError, "support"):
            c.summarize(data, items, "validation", "1", False)

    @patch.object(stats, "verify_if_frozen")
    def test_invariant_path_has_a_single_value(self, _):
        items, data = records(fixed=True)
        result = c.summarize(data, items, "validation", "1", True)
        self.assertIsNone(result["interval"])
        self.assertEqual(result["bootstrap"]["valid_replicates"], 10000)
        self.assertEqual(result["descriptives"]["sample_sd"], 0.)
        self.assertEqual(tables._mean(result), "0.2500 fixed")
        items[1029] = items[1000]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            c.summarize(data, items, "validation", "1", False)

    def test_tsv_keeps_counts_for_empty_bins(self):
        rows = list(csv.DictReader(StringIO(tables._tsv(tables.FIELDS, [
            [b[k] for k in tables.FIELDS] for b in c.bins([.15], [0])])), delimiter="\t"))
        self.assertEqual(rows[0]["n"], "0")
        self.assertEqual(rows[0]["observed_rate"], "")
        self.assertEqual(rows[1]["observed_rate"], "0.0")

    def test_linked_evidence_rejects_changed_bytes_or_ambiguous_link(self):
        with TemporaryDirectory() as tmp:
            folder, data = Path(tmp), b'{"a":1}'
            name = f"fixture-{sha256(data).hexdigest()[:16]}.json"
            (folder / name).write_bytes(data)
            link = folder / "fixture.md"
            link.write_text(f"[Results]({name})", encoding="utf-8")
            self.assertEqual(c._linked(folder, "fixture")[0], {"a": 1})
            (folder / name).write_bytes(b'{"a":2}')
            with self.assertRaisesRegex(ValueError, "checksum"):
                c._linked(folder, "fixture")
            link.write_text(f"[A]({name}) [B](fixture-0000000000000000.json)", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "one linked"):
                c._linked(folder, "fixture")


if __name__ == "__main__":
    unittest.main()
