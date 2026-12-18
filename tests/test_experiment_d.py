"""Regression checks for the split-matched 2 × 2 analysis and T6."""
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import b_statistics as stats, d_tables as tables, experiment_d as d, paired_statistics


def contrast(values):
    blocks = dict.fromkeys(d.SPLITS)
    blocks.update(values)
    endpoint = {"block_values": blocks, "undefined_reasons": {
        s: ["undefined", None] for s, v in values.items() if v is None}}
    return {"paired_splits": list(values), "endpoints": {k: endpoint for k in d.reproduce.HEADLINES},
            "excluded": {s: "failed" for s in d.SPLITS if s not in values}}


class DifferenceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))
        stats._bootstrap.cache_clear()
        self.addCleanup(stats._bootstrap.cache_clear)

    def test_roster_and_edge_orientation(self):
        self.assertEqual(len(d.SYSTEMS), 32)
        self.assertEqual(len(d.PAIRS), 39)
        self.assertEqual(len(d.GUARDS), 4)
        self.assertFalse(any(k[0].startswith("S") for k in d.PAIRS))
        self.assertEqual(len(set(d.EDGES)), 4)
        for c, ref in d.EDGES:
            a, b = c.split("-"), ref.split("-")
            self.assertTrue((a[0] == b[0] and (a[1], b[1]) == ("out", "in")) or
                            (a[1] == b[1] and (a[0], b[0]) == ("ordinal", "onehot")))

    def test_four_way_intersection_precedes_averaging_and_resampling(self):
        alt = contrast({2003: .375, 2002: .25, 2000: -.8, 2004: .5})
        ref = contrast({2001: .9, 2002: .125, 2003: .25, 2004: .375})
        row = d._change(alt, ref)[tables.GAP]
        self.assertEqual(row["estimate"], .125)
        self.assertEqual(row["interval"], [.125, .125])
        self.assertEqual(row["valid_replicates"], 10000)
        self.assertEqual(row["condition_mean_matched"], .375)
        self.assertEqual(row["reference_mean_matched"], .25)
        self.assertEqual(row["descriptives"]["completed"], 3)
        self.assertTrue(row["valid_only"])
        self.assertEqual([s for s, v in row["block_values"].items() if v is not None], [2002, 2003, 2004])

    def test_no_shared_block_or_one_shared_block_has_no_interval(self):
        for alt, estimate in (({}, None), ({2001: .1}, None), ({2002: .5}, .25)):
            row = d._change(contrast(alt), contrast({2002: .25}))[tables.BA]
            self.assertEqual(row["estimate"], estimate)
            self.assertIsNone(row["interval"])
            self.assertEqual(row["valid_replicates"], 0)
            self.assertIn("no_interval_reason", row)
            self.assertEqual(row["descriptives"]["completed"], int(estimate is not None))

    def test_undefined_values_stay_in_the_draw_population(self):
        alt, ref = contrast({2000: None, 2001: .5, 2002: .8}), contrast({2002: .7, 2000: .1, 2001: .4})
        row = d._change(alt, ref)[tables.GAP]
        self.assertEqual(row["descriptives"]["completed"], 3)
        self.assertEqual(row["descriptives"]["metric_valid"], 2)
        self.assertEqual(row["undefined_reasons"], {2000: [["undefined", None], None]})
        self.assertIsNone(row["interval"])
        self.assertIsNone(row["estimate"])
        self.assertGreater(row["undefined_replicates"], 0)
        self.assertGreater(row["valid_replicates"], 0)
        self.assertAlmostEqual(row["valid_only_interval"][0], .1)
        self.assertAlmostEqual(row["condition_mean_matched"], .65)
        self.assertAlmostEqual(row["reference_mean_matched"], .55)

    def test_exclusions_retain_both_causes_on_a_shared_failure(self):
        a = {"excluded": {2000: "first", 2001: "also first"}}
        b = {"excluded": {2000: "second", 2002: "also second"}}
        row = d._pair(d._exclusions("a", "b", a, b))
        self.assertEqual(row["excluded"][2000], {"a": "first", "b": "second"})
        self.assertEqual(row["paired_splits"], list(range(2003, 2010)))
        self.assertTrue(row["valid_only_due_to_run_failures"])

    def test_mismatched_conditions_fail_before_pairing(self):
        with self.assertRaisesRegex(ValueError, "ordered D block"):
            d._collect("german", "ordinal-in", iter([("german", "ordinal-out", 2000)]), {}, set(), {}, None)

    def test_population_must_be_identical_and_attempts_distinct_across_conditions(self):
        populations, attempts = {}, set()
        run = SimpleNamespace(observation_ids=["p", "q"], entity_ids=["p", "q"], y_true=[0, 1], groups=[0, 1],
                              decisions=[0, 0], block_id=2000, run_id="out")
        item = dict(prediction_run_id="out", prediction_status="completed", training_seed=1000, system="NN",
                    split_seed=2000, fit_run_id="parent")
        def check():
            d._check_block(2000, {"NN": run}, {"NN": item}, {"test_rows": 2}, attempts, populations)
        with patch.object(d, "SYSTEMS", ("NN",)):
            check()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                check()
            item["prediction_run_id"] = run.run_id = "new"
            item["fit_run_id"] = "new parent"
            run.groups = [1, 0]
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                check()

    def test_prior_report_disagreement_is_rejected(self):
        prior = {"systems": {"NN": {"value": .6}}, "policies": {}, "comparisons": []}
        result = {"conditions": {d.REFERENCE: {**prior, "systems": {"NN": {"value": .7}}}}}
        with patch.object(d, "SYSTEMS", ("NN",)), patch.object(d, "GUARDS", ()):
            with self.assertRaisesRegex(ValueError, "differ from B"):
                d._check_reference(result, prior)

    def test_primary_export_keeps_empty_positions_and_matched_means(self):
        alt, ref = contrast({2001: .75, 2004: .5}), contrast({2002: .1, 2004: .25})
        diff = dict(condition="ordinal-in", reference=d.REFERENCE, contrast="C2", tag="NN", left="ADB",
                    right="NN", excluded=d._exclusions("ordinal-in", d.REFERENCE, alt, ref), endpoints=d._change(alt, ref))
        report = json.loads(d._content({"dataset": "german", "differences": [diff]}))
        data = tables._tsv([report], primary=True)
        rows = list(csv.DictReader(StringIO(data), delimiter="\t"))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["kind"], "did")
            self.assertEqual(row["s4"], "0.25")
            self.assertEqual(row["s1"], "")
            self.assertEqual(row["s2"], "")
            self.assertEqual(row["condition_mean_matched"], "0.5")
            self.assertEqual(row["reference_mean_matched"], "0.25")
            self.assertEqual(row["lower_95"], "")
            self.assertEqual(row["valid_only"], "True")
            self.assertNotIn(None, row)

    def test_changed_primary_export_and_evidence_digest_are_rejected(self):
        with TemporaryDirectory() as folder, patch.object(tables, "verified_reports", return_value=[]):
            folder = Path(folder)
            (folder / tables.PRIMARY).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "differs"):
                tables.verified_primary(folder)
            name = "adult-d-0000000000000000.json"
            (folder / name).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                tables._load(folder, name, "adult", {})
