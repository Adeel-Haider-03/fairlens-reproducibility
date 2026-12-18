"""Registered five-index contrasts, alias handling, sparse endpoints and aggregate replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from research.evaluation import evaluate_predictions
from scripts import experiment_t2 as driver, t2_statistics as t2, t2_tables
from scripts.paired_statistics import bootstrap_scalar_runs


def _arm(values, key=t2.BA):
    return {s: {key: {"value": v, "reason": "undefined" if v is None else None}}
            for s, v in zip(t2.SEEDS, values, strict=True)}


def _runs(rung, stage="baseline"):
    return {s: {"dataset": "adult", "family": "RF", "stage": stage, "rung": rung, "legacy_seed": s,
                "test_ids_sha256": str(s), "alias": False, "run_id": f"run{s}", "recovered": False,
                "binding_id": str(s), "partition_id": str(s), "comparator_binding_id": str(s)}
            for s in t2.SEEDS}


class T2StatisticsTests(unittest.TestCase):
    def test_grid_counts_and_assignment_coverage(self):
        keys = list(t2.design())
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), 900)
        self.assertEqual(sum(t2.predecessor(k) is not None for k in keys), 784 + 4)
        with self.assertRaisesRegex(ValueError, "Missing"):
            t2.index_records([])
        item = dict(_runs("historical")[42], status="success")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            t2.index_records([item, item])

    def test_matched_draws_use_same_indices_and_later_minus_earlier(self):
        left = [.7, .6, .75, .78, .82]
        right = [.65, .62, .73, .74, .78]
        row = t2.summary(t2.BA, _arm(left), _arm(right))
        reference = bootstrap_scalar_runs(dict(zip(t2.SEEDS, left)), dict(zip(t2.SEEDS, right)), pairing="matched")
        self.assertEqual([row["low_95"], row["high_95"]], reference["interval"])
        self.assertAlmostEqual(row["mean"], reference["estimate"])
        self.assertEqual(row["s0"], left[0]-right[0])
        self.assertEqual(row["s4"], left[4]-right[4])
        self.assertEqual(row["valid_replicates"], 10000)
        self.assertEqual(row["interval_scope"], "full")
        self.assertAlmostEqual(row["left_mean_matched"], sum(left)/5)

    def test_missing_metric_keeps_reasons_and_invalidates_sampled_replicates(self):
        values = [.4, .6, None, .9, .8]
        row = t2.summary("di", _arm(values, "di"))
        self.assertEqual(row["metric_valid"], 4)
        self.assertEqual(row["interval_scope"], "valid_only")
        self.assertEqual(json.loads(row["undefined_reasons"]), {"44": ["undefined"]})
        self.assertEqual(row["undefined_replicates"] + row["valid_replicates"], 10000)
        self.assertGreater(row["undefined_replicates"], 0)
        log = t2.summary("log_di", _arm(values, "log_di"))
        self.assertIsNone(log["low_95"])
        self.assertEqual(log["interval_scope"], "unavailable")
        one = t2.summary(t2.BA, _arm([.5, None, None, None, None]))
        self.assertEqual(one["mean"], .5)
        self.assertIsNone(one["sample_sd"])
        self.assertIsNone(one["high_95"])

    def test_no_smoothing_of_di_and_all_counts_retained(self):
        metrics = evaluate_predictions([0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 1, 1],
                                       [.1, .1, .1, .1], score_semantics="outcome_probability")
        row = t2.flatten(metrics)
        self.assertEqual(len(row), 80)
        self.assertEqual(row["group_1.false_negative"]["value"], 1)
        self.assertIsNone(row["di"]["value"])
        self.assertIsNone(row["log_di"]["value"])
        self.assertTrue(row["log_di"]["reason"])

    def test_test_ids_and_legacy_indices_are_distinct_checks(self):
        prior = _runs("german_group")
        split = _runs("joint_60_20_20_split")
        with self.assertRaisesRegex(ValueError, "test ID"):
            t2.check_pair(split, prior)
        for s in t2.SEEDS:
            split[s]["test_ids_sha256"] = "joint" + str(s)
        self.assertEqual(t2.check_pair(split, prior), "index_only")
        split[43]["legacy_seed"] = 42
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            t2.check_pair(split, prior)
        label = _runs("favorable_labels")
        label[45]["partition_id"] = "relabelled"
        self.assertEqual(t2.check_pair(label, _runs("historical")), "same_test_ids")

    def test_d18_comparator_and_aliased_rung(self):
        a, b = _runs("d18", "d18_baseline"), _runs("historical")
        self.assertEqual(t2.check_pair(a, b), "same_test_ids")
        a[45]["comparator_binding_id"] = "42"
        with self.assertRaisesRegex(ValueError, "D18"):
            t2.check_pair(a, b)
        a, b = _runs("german_group"), _runs("separated_rng")
        a[42].update(alias=True, run_id="other")
        with self.assertRaisesRegex(ValueError, "alias"):
            t2.check_pair(a, b)

    def test_original_worker_failure_and_blocked_children_are_counted_separately(self):
        for stage in ("adb", "ceo_fpr", "historical_guard"):
            runs = _runs("joint_60_20_20_split", stage)
            runs[45]["recovered"] = True
            counts = t2._arm_counts(runs)
            self.assertEqual(counts["planned"], 5)
            self.assertEqual(counts["attempted"], 6 if stage == "adb" else 5)
            self.assertEqual(counts["infrastructure_failed"], int(stage == "adb"))
            self.assertEqual(counts["initially_blocked"], int(stage != "adb"))

    def test_release_replay_rejects_edited_export_or_page(self):
        def render(ref, files, name):
            return f"[record]({name})\n".encode()
        content = b"run\n42\n"
        ref = {**driver.registration(),
               "inputs": {"completion": {"sha256": driver.t2_inputs.COMPLETION_SHA256}},
               "comparison": {"paper": {"sha256": driver.t2_sources.TABLE_HASH}},
               "files": {"systems": {"path": "test.tsv", "rows": 1,
                                     "sha256": driver.sha256(content).hexdigest()}}}
        with TemporaryDirectory() as tmp, patch.object(t2_tables, "render", render), \
                patch.multiple(driver, FILES={"systems": "test.tsv"}, SIZES={"systems": 1}):
            folder = Path(tmp)
            page = driver.publish(ref, {"systems": content}, folder)
            self.assertEqual(driver.verify(folder)["table"], "T2")
            (folder/"test.tsv").write_bytes(b"run\n43\n")
            with self.assertRaisesRegex(ValueError, "coverage"):
                driver.verify(folder)
            (folder/"test.tsv").write_bytes(content)
            page.write_bytes(page.read_bytes()+b"edited")
            with self.assertRaisesRegex(ValueError, "Markdown"):
                driver.verify(folder)
