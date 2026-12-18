"""Training-seed pairing, fixed-test uncertainty and T7 exports."""
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import experiment_f as f, f_tables, paired_statistics, seed_statistics as stats


def series(values, key="balanced_accuracy"):
    return {s: {key: {"value": v, "reason": "undefined" if v is None else None}} for s, v in values.items()}


class FixedTestTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))
        stats._bootstrap.cache_clear()
        self.addCleanup(stats._bootstrap.cache_clear)

    def test_intersect_seeds_before_drawing_and_retain_marginals(self):
        a = series({1000: .75, 1002: .875, 1003: 0.})
        b = series({1002: .75, 1000: .625, 1001: 1.})
        with patch.object(stats, "ALL_ENDPOINTS", (f_tables.BA,)):
            row = stats.endpoints(f.SEEDS, a, b)[f_tables.BA]
            single = stats.endpoints(f.SEEDS, a)[f_tables.BA]
        self.assertEqual(row["interval"], [.125, .125])
        self.assertEqual(row["estimate"], .125)
        self.assertEqual(row["left_mean_matched"], .8125)
        self.assertEqual(row["right_mean_matched"], .6875)
        self.assertEqual(row["descriptives"]["metric_valid"], 2)
        self.assertEqual(single["descriptives"]["metric_valid"], 3)
        self.assertIsNone(row["block_values"][1003])
        self.assertEqual(single["block_values"][1003], 0.)
        self.assertEqual(row["valid_replicates"], 10000)
        self.assertTrue(row["valid_only"])
        self.assertEqual(len(row["block_values"]), 10)

    def test_bootstrap_equals_registered_api_for_nonconstant_ordered_pairs(self):
        left, right = {1003: .25, 1000: .8, 1009: .9}, {1009: .5, 1000: .5, 1003: .4}
        row = stats._endpoint(f_tables.BA, f.SEEDS, sorted(left), [series(left), series(right)])
        expected = paired_statistics.bootstrap_scalar_runs(left, right, pairing="matched")
        for k in ("interval", "estimate", "valid_replicates", "undefined_replicates"):
            self.assertEqual(expected[k], row[k])
        self.assertEqual(row["descriptives"]["range"], [left[1003] - right[1003], left[1009] - right[1009]])
        self.assertGreater(row["descriptives"]["sample_sd"], 0)

    def test_replication_retains_completed_but_undefined_metrics(self):
        for key in ("di", "log_di"):
            arm = series({1000: None, 1001: .8, 1002: .2}, key)
            row = stats._endpoint(key, f.SEEDS, sorted(arm), [arm])
            self.assertEqual(row["descriptives"]["completed_metric_undefined"], 1)
            self.assertEqual(row["undefined_reasons"], {1000: ["undefined"]})
            self.assertGreater(row["valid_replicates"], 0)
            self.assertGreater(row["undefined_replicates"], 0)
            self.assertEqual(row["valid_replicates"] + row["undefined_replicates"], 10000)
            self.assertIsNone(row["estimate"])
            self.assertIsNone(row["interval"])
            self.assertEqual(row["valid_only_interval"] is None, key == "log_di")

    def test_zero_or_one_valid_seed_does_not_get_an_interval(self):
        for values in ({}, {1002: .5}, {1000: None, 1001: None}, {1001: None, 1004: .25}):
            row = stats._endpoint(f_tables.BA, f.SEEDS, sorted(values), [series(values)])
            self.assertIsNone(row["interval"])
            self.assertIsNone(row["valid_only_interval"])
            self.assertIsNone(row["descriptives"]["sample_sd"])
            self.assertIn("no_interval_reason", row)

    def test_rate_cases_retain_zero_rates(self):
        pairs = [(None, .6), (0., .3), (.5, 0.), (0., 0.), (.5, .7)]
        cases = stats.di_rate_cases({i: {f"group_{g}.selection_rate": {"value": v} for g, v in enumerate(pair)}
                                     for i, pair in enumerate(pairs, 1000)})
        for s, k in enumerate(("missing_group", "zero_over_positive", "positive_over_zero", "zero_over_zero"), 1000):
            self.assertEqual(cases[k], {"count": 1, "seeds": [s]})

    def test_misaligned_seed_ids_fail(self):
        for planned in ((1000, 1000), (1003, 1000), (1001,)):
            with self.assertRaisesRegex(ValueError, "seed"):
                stats.endpoints(planned, series({1000: .5}))

    def test_export_distinguishes_failures_and_undefined_positions(self):
        arm = series({1000: .2, 1002: None, 1003: .6})
        result = stats._endpoint(f_tables.BA, f.SEEDS, sorted(arm), [arm])
        record = {"epochs": 50, "weight": .1, "excluded": {s: "blocked" for s in f.SEEDS if s not in arm},
                  "endpoints": {f_tables.BA: result}}
        report = json.loads(json.dumps({"systems": {"ADB": record}, "dataset": "german", "comparisons": []}))
        with patch.object(f_tables, "SYSTEMS", {"ADB": {}}), patch.object(f_tables, "ALL_ENDPOINTS", (f_tables.BA,)):
            text = f_tables._tsv([report])
        row, = csv.DictReader(StringIO(text), delimiter="\t")
        self.assertEqual(row["1000"], "0.2")
        self.assertEqual(row["1001"], row["1002"])
        self.assertIn("1001", row["unavailable_seeds"])
        self.assertNotIn("1002", row["unavailable_seeds"])
        self.assertEqual(json.loads(row["undefined_reasons"]), {"1002": ["undefined"]})
        self.assertEqual(row["lower_95"], "")
        self.assertNotEqual(row["valid_only_lower_95"], "")
        self.assertNotIn(None, row)


class GridTests(unittest.TestCase):
    def test_predeclared_pairs_use_the_correct_control_and_parent(self):
        self.assertEqual(len(f.SYSTEMS), 26)
        self.assertEqual(len({(x["left"], x["right"]) for x in f.COMPARISONS}), 39)
        self.assertEqual(Counter(x["contrast"] for x in f.COMPARISONS),
                         {k: (7 if k == "adb-primary" else 8) for k in f_tables.CONTRASTS})
        for row in f.COMPARISONS:
            a, b = row["left"], row["right"]
            self.assertNotEqual(a, b)
            if row["contrast"] == "adb-primary":
                self.assertEqual(b, f.PRIMARY)
            elif row["contrast"] == "adb-nn":
                self.assertEqual(b, f"NN-{row['epochs']}")
            elif row["contrast"] == "ceo-to":
                self.assertEqual(f.SYSTEMS[a]["parent"], f.SYSTEMS[b]["parent"])
            else:
                self.assertEqual(f.SYSTEMS[a]["parent"], b)

    def test_receipt_cannot_change_parent_reuse_attempt_or_switch_rows(self):
        names = {"a": {}, "p": {"parent": "a"}}
        ids = ("fit_run_id", "prediction_run_id", "fit_node_id", "prediction_node_id")
        items = {n: dict(system=n, training_seed=1000, split_seed=2000, prediction_status="completed",
                         **{k: n+k for k in ids}) for n in names}
        items["p"].update({"parent_"+k: items["a"][k] for k in ids})
        runs = {n: SimpleNamespace(block_id=1000, run_id=items[n]["prediction_run_id"], decisions=[1, 0],
                                  observation_ids=["x", "y"], entity_ids=["1", "2"], y_true=[0, 1], groups=[1, 0])
                for n in names}
        def check():
            f._check_cell(1000, runs, items, set(), {"test_rows": 2}, runs["a"])
        with patch.object(f, "SYSTEMS", names):
            check()
            with patch.dict(items["p"], parent_fit_run_id="another"), self.assertRaisesRegex(ValueError, "parent"):
                check()
            with patch.dict(items["p"], fit_run_id=items["a"]["fit_run_id"]), self.assertRaisesRegex(ValueError, "reused"):
                check()
            runs["p"].y_true = [1, 0]
            with self.assertRaisesRegex(ValueError, "population"):
                check()

    def test_unexpected_seed_order_rejected(self):
        with self.assertRaisesRegex(ValueError, "ordered F assignment"):
            f._collect("adult", iter([("adult", 1001)]), {}, {}, set())

    def test_evidence_names_are_content_bound(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            name = "adult-f-0000000000000000.json"
            (folder / name).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                f_tables._load(folder, "adult", name, {})
