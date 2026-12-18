"""Check pairing, sign classification, inference and publication for the COMPAS sensitivity."""
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import d21, d21_results, d21_table, paired_statistics
from scripts.d21_cohort import Cohort
from scripts.paired_statistics import PredictionRun


BA, EO = "balanced_accuracy", "equalized_odds_gap"
PAIRS = {("C1", "test"): ("L", "R")}


def fixture(exp):
    ids = np.arange(7)
    labels = np.array([0, 1, 0, 1, 0, 0, 0])
    groups = np.array([0, 0, 1, 1, 0, 0, 1])
    retained = ids < 4
    evidence = {"full": {"row_count": 7, "group_label_counts": dict(a0_y0=3, a0_y1=1, a1_y0=2, a1_y1=1)},
                "retained": {"row_count": 4, "group_label_counts": dict(a0_y0=1, a0_y1=1, a1_y0=1, a1_y1=1)}}
    cohorts = {s: Cohort((ids, labels, groups, ids), retained, evidence) for s in range(2000, 2010)}
    left, right = np.array([1, 1, 0, 1, 0, 0, 0]), np.array([0, 1, 0, 1, 1, 1, 1])
    runs, inputs, stability = {}, {}, {}
    for name in ("L", "R"):
        runs[name], inputs[name] = {}, {}
        stability[name] = {"training_seed_insensitivity_verified": True,
                           "path_evidence": "test path", "sources": ["test source"]}
        seeds = range(1000, 1030) if exp == "A" else range(2000, 2010)
        for s in seeds if name == "L" else reversed(seeds):
            # Reverse the final split so an unpaired bootstrap is detectable.
            decisions = left if (name == "L") != (s == 2009) else right
            run_id = f"{name}-{s}"
            runs[name][s] = PredictionRun(run_id, ids, labels, groups, decisions, s, ids,
                                          decisions.astype(float), "outcome_probability")
            inputs[name][s] = {"prediction_status": "completed", "system": name, "prediction_run_id": run_id,
                               "training_seed": s if exp == "A" else 1000, "split_seed": s if exp == "B" else 2000}
    return dict(experiment=exp, runs=runs, inputs=inputs, cohorts=cohorts, pairs=PAIRS,
                stability=stability if exp == "A" else None)


class D21Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))

    def test_training_seed_invariance_and_exact_signs(self):
        report = d21_results.analyze(**fixture("A"))
        row, = report["comparisons"]
        self.assertEqual(row["full"][BA]["exact_mean"], "1/5")
        self.assertEqual(row["retained"][BA]["exact_mean"], "-1/4")
        self.assertIsNone(row["full"][BA]["interval"])
        self.assertEqual(row["full"][BA]["valid_replicates"], 10_000)
        self.assertEqual(row["reversals"], [BA])
        self.assertEqual(report["reversal_counts"], {BA: 1, EO: 0})
        self.assertEqual(row["retained"][EO]["descriptives"]["sample_sd"], 0)
        self.assertEqual(report["systems"]["L"]["retained"][BA]["estimate"], .75)

    def test_constant_outputs_alone_do_not_establish_invariance(self):
        args = fixture("A")
        args["stability"]["L"]["training_seed_insensitivity_verified"] = False
        report = d21_results.analyze(**args)
        entry = report["comparisons"][0]["full"][BA]
        self.assertFalse(entry["conditional_value"])
        np.testing.assert_allclose(entry["interval"], [.2, .2])

    def test_split_estimates_preserve_split_pairing_and_all_individual_values(self):
        report = d21_results.analyze(**fixture("B"))
        row, = report["comparisons"]
        self.assertEqual(row["reversals"], [BA])
        self.assertEqual(row["split_reversals"][BA], list(range(2000, 2010)))
        self.assertEqual(row["split_reversals"][EO], [])
        self.assertEqual(row["retained"][BA]["exact_mean"], "-1/5")
        self.assertEqual(row["full"][BA]["block_values"], {s: .2 if s < 2009 else -.2 for s in range(2000, 2010)})
        self.assertAlmostEqual(row["full"][BA]["estimate"], .16)
        np.testing.assert_allclose(row["full"][BA]["interval"], [.08, .20])
        self.assertEqual(row["full"][BA]["descriptives"]["metric_valid"], 10)

    def test_an_exact_tie_is_not_a_reversal_even_when_float_estimates_differ(self):
        full = {BA: {"sign": 0, "estimate": -1e-17}, EO: {"sign": -1, "estimate": -1e-6}}
        kept = {BA: {"sign": 1, "estimate": .1}, EO: {"sign": 1, "estimate": 1e-6}}
        self.assertEqual(d21_results.compare_signs(full, kept), [EO])

    def test_reject_missing_blocks_reused_or_mislabeled_attempts(self):
        args = fixture("B")
        del args["runs"]["L"][2000]
        with self.assertRaisesRegex(ValueError, "Missing"):
            d21_results.analyze(**args)
        for field, change in (("prediction_run_id", "R-2000"), ("training_seed", 1001),
                              ("split_seed", 2001), ("prediction_status", "blocked")):
            args = fixture("B")
            args["inputs"]["L"][2000][field] = change
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "receipt"):
                d21_results.analyze(**args)

    def test_reject_wrong_reused_reference_attempt(self):
        args = fixture("B")
        items = {n: {**r[2000], "prediction_node_id": n, "predictions_sha256": "ok"}
                 for n, r in args["inputs"].items()}
        reference = {n: {1000: {**r, "predictions_sha256": "wrong"}} for n, r in items.items()}
        block = {n: r[2000] for n, r in args["runs"].items()}
        with patch("scripts.d21_blocks.iter_b_blocks", return_value=[(2000, block, items, {})]), \
                patch.object(d21, "SYSTEMS", set(items)), patch.object(d21, "_binding"), \
                self.assertRaisesRegex(ValueError, "same s0/m0"):
            d21._experiment_b(None, args["cohorts"], "gates", reference)

    def test_table_and_content_addressed_evidence_replay(self):
        report = {"experiments": {exp: d21_results.analyze(**fixture(exp)) for exp in ("A", "B")},
                  "cohorts": {s: cohort.evidence for s, cohort in fixture("B")["cohorts"].items()}}
        with TemporaryDirectory() as tmp:
            table = d21.write(report, Path(tmp))
            evidence, = Path(tmp).glob("*.json")
            data = evidence.read_bytes()
            self.assertEqual(evidence.name, f"compas-d21-{sha256(data).hexdigest()[:16]}.json")
            rendered = d21_table.render(json.loads(data), evidence.name)
            self.assertEqual(table.read_bytes(), rendered.encode())
            self.assertIn(evidence.name, rendered)
            self.assertIn("−25.00 †", rendered)
            self.assertIn("**+20.00**", rendered)
            self.assertIn("s9 | 7 → 4", rendered)
            self.assertIn("| A | 1/39 | 0/39 | 1/39 |", rendered)
