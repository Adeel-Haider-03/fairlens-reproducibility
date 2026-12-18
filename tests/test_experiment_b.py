"""Split-block estimators, exclusions, event counts and evidence rendering for Experiment B."""
import csv
from fractions import Fraction
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import b_statistics as b, b_tables, experiment_b as driver, paired_statistics as stats


BA, EO = "balanced_accuracy", "equalized_odds_gap"


def values(series, key=BA):
    return {s: {key: {"value": v, "reason": "undefined" if v is None else None}}
            for s, v in enumerate(series, 2000)}


def metrics(ba, gap, recall=80):
    return {BA: Fraction(ba, 100), EO: Fraction(gap, 100),
            "group_0_recall": Fraction(recall, 100), "group_1_recall": Fraction(4, 5)}


class SplitAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(stats, "verify_if_frozen"))
        b._bootstrap.cache_clear()
        self.addCleanup(b._bootstrap.cache_clear)

    def test_pairing_uses_only_shared_splits_and_marginals_keep_their_own_blocks(self):
        left = values([.4, .75, .80, .90, .95])
        right = dict(reversed(list(values([.1, .25, .30, .4, .45, .5]).items())))
        del right[2000]
        with patch.object(b, "ALL_ENDPOINTS", [BA]):
            diff = b.endpoints(left, right)[BA]
            single = b.endpoints(left)[BA]
        self.assertAlmostEqual(diff["estimate"], .5)
        self.assertEqual(diff["interval"], [.5, .5])
        self.assertIsNone(diff["block_values"][2000])
        self.assertIsNone(diff["block_values"][2005])
        self.assertEqual(len(diff["block_values"]), 10)
        self.assertEqual(diff["descriptives"]["metric_valid"], 4)
        self.assertTrue(diff["valid_only"])
        self.assertEqual(single["descriptives"]["metric_valid"], 5)
        self.assertEqual(single["block_values"][2000], .4)
        self.assertEqual(single["valid_replicates"], 10_000)

    def test_undefined_metric_stays_in_the_bootstrap_population(self):
        seq = [.5, .7, None, .4, .9]
        for key in (BA, "log_di"):
            row = b._endpoint(key, [values(seq, key), values([.1] * 5, key)])
            self.assertEqual(row["undefined_reasons"], {2002: ["undefined", None]})
            self.assertIsNone(row["estimate"])
            self.assertIsNone(row["interval"])
            self.assertEqual(row["descriptives"]["completed_metric_undefined"], 1)
            self.assertGreater(row["valid_replicates"], 0)
            self.assertEqual(row["valid_replicates"] + row["undefined_replicates"], 10_000)
            self.assertEqual(row["valid_only_interval"] is None, key == "log_di")

    def test_no_evaluable_blocks_or_only_one_do_not_get_mean_intervals(self):
        for series in ([], [.6], [None, None], [None, .9]):
            row = b._endpoint(BA, [values(series)])
            self.assertIsNone(row["interval"])
            self.assertIsNone(row["valid_only_interval"])
            self.assertTrue(row["no_interval_reason"])
            self.assertEqual(row["descriptives"]["metric_valid"], sum(v is not None for v in series))
        self.assertEqual(b._endpoint(BA, [values([.6])])["estimate"], .6)

    def test_di_zero_cases_are_not_smoothed(self):
        pairs = [(None, .2), (0, .2), (.2, 0), (0, 0), (.3, .5)]
        cases = b.di_cases({s: {f"group_{g}.selection_rate": {"value": v} for g, v in enumerate(pair)}
                            for s, pair in enumerate(pairs, 2000)})
        for s, key in enumerate(("missing_group", "zero_over_positive", "positive_over_zero", "zero_over_zero"), 2000):
            self.assertEqual(cases[key], {"count": 1, "splits": [s]})

    def test_descriptive_events_can_overlap_and_respect_the_exact_margin(self):
        left = {s: metrics(78, 19, 77) for s in b.SPLITS}
        right = {s: metrics(80, 20) for s in b.SPLITS}
        left[2000], left[2001] = "blocked by fit", metrics(77, 19, 78)
        out = b.paired_events(left, right)
        self.assertEqual(out["joint_improvement"]["numerator"], 8)
        self.assertEqual(out["recall_deterioration"]["numerator"], 8)
        self.assertEqual(out["recall_deterioration"]["groups_by_split"][2002], ["group_0_recall"])
        for record in out.values():
            self.assertEqual(record["evaluable"], 9)
            self.assertEqual(record["excluded"], {2000: "blocked by fit"})
            self.assertNotIn("wilson95", record)
        self.assertIsNone(b.frequency({2000: "not chosen"}, outside=[2000])["rate"])

    def test_guards_count_only_selected_fallback_failures_and_accepted_deteriorations(self):
        name = "Guard[25]"
        inputs = {name: {}, "RW-RF": {}, "CEO(ADB)": {}}
        scores = {name: {}, "RW-RF": {}}
        for s in b.SPLITS:
            accepted = s < 2003
            inputs["RW-RF"][s], inputs["CEO(ADB)"][s] = {"prediction_run_id": "f"}, {"prediction_run_id": "c"}
            inputs[name][s] = {"selected_role": "candidate" if accepted else "fallback", "fallback_run_id": "f",
                               "candidate_run_id": "c", "selected_run_id": "c" if accepted else "f",
                               "fallback_status": "failed" if s == 2009 else "success",
                               "gates": {"support": {"passed": True}}, "triggers": [] if accepted else ["candidate_failed"]}
            scores[name][s] = metrics(80, 15)
            scores["RW-RF"][s] = metrics(79, 10)
        scores["RW-RF"][2001] = "failed"
        result = b.policy_events(name, inputs, scores)
        self.assertEqual(result["acceptance"]["numerator"], 3)
        self.assertEqual(result["deterioration"]["eligible"], 3)
        self.assertEqual(result["deterioration"]["evaluable"], 2)
        self.assertEqual(result["deterioration"]["positive_splits"], [2000, 2002])
        self.assertEqual(result["selected_fallback_failure"]["numerator"], 1)
        self.assertEqual(result["selected_fallback_failure"]["evaluable"], 7)
        inputs[name][2000]["selected_run_id"] = "f"
        with self.assertRaisesRegex(ValueError, "selected source"):
            b.policy_events(name, inputs, scores)

    def test_driver_does_not_accept_repeated_attempts_or_mismatched_test_rows(self):
        items = {n: {"prediction_run_id": "run", "prediction_status": "completed", "training_seed": 1000,
                     "system": n, "split_seed": 2000} for n in ("A", "B")}
        runs = {n: SimpleNamespace(block_id=2000, run_id="run", observation_ids=[1], y_true=[0],
                                   groups=[0], entity_ids=[1], score_semantics="outcome_probability") for n in items}
        common = dict(manifest_id="manifest", gates_sha256="gates", test_rows=1)
        blocks = [("compas", 2000, runs, items, common)]
        with patch.object(driver, "NAMES", tuple(items)), patch.object(driver.reproduce, "observed_endpoints",
                return_value={2000: {}}), patch.object(driver.reliability_events, "evaluate_run", return_value={}):
            with self.assertRaisesRegex(ValueError, "counted twice"):
                driver._collect("compas", blocks, common)
            items["B"]["prediction_run_id"] = runs["B"].run_id = "run2"
            runs["B"].groups = [1]
            with self.assertRaisesRegex(ValueError, "test population"):
                driver._collect("compas", blocks, common)

    def test_endpoint_export_handles_zero_valid_metrics_and_nonzero_near_zero_bounds(self):
        self.assertEqual(b_tables._number(.0000065), "+0.00065")
        self.assertEqual(b_tables._number(-.0000279), "−0.00279")
        entry = b._endpoint(BA, [values([None] * 10)])
        data = {"dataset": "test", "systems": {"Model": {"excluded": {}, "endpoints": {BA: entry}}},
                "comparisons": []}
        with patch.object(b_tables, "ALL_ENDPOINTS", [BA]):
            out = b_tables._tsv(json.loads(json.dumps(data)))
        row, = csv.DictReader(StringIO(out), delimiter="\t")
        self.assertEqual(row["metric_valid"], "0")
        self.assertEqual(row["undefined_replicates"], "10000")
        self.assertEqual(row["min"], "")
        self.assertEqual(row["upper_95"], "")
        self.assertEqual(row["s9"], "")
        self.assertEqual(len(json.loads(row["undefined_reasons"])), 10)
