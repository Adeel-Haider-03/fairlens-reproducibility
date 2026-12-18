"""Small checks for T5 population alignment, exact event rules and the three exports."""
from copy import deepcopy
import csv
from fractions import Fraction
from io import StringIO
from statistics import mean
import unittest
from unittest.mock import patch

from scripts import experiment_t5 as t, t5_tables as tables


def effects(values):
    e = {"block_values": {str(s): v for s, v in values.items()}, "estimate": mean(values.values())}
    return {"paired": sorted(values), "endpoints": {k: deepcopy(e) for k in (t.BA, t.GAP)}}


def system_metrics():
    # Denominators allow exact ties at the 2 pp threshold.
    values = {}
    for g, tp, fp in ((0, 45, 3), (1, 44, 4)):
        values.update({f"group_{g}.{k}": v for k, v in {
            "actual_favorable": 50, "actual_adverse": 50, "true_positive": tp,
            "false_positive": fp, "recall": tp/50}.items()})
    values.update({t.BA: .91, t.GAP: .02})
    return {"splits": {"2000": {"test_rows": 200}},
            "inputs": {"L": {"2000": {"prediction_status": "completed"}}},
            "systems": {"L": {"endpoints": {k: {"block_values": {"2000": v}} for k, v in values.items()}}}}


class MatchedComparisonTests(unittest.TestCase):
    def test_c6_intersection_changes_average(self):
        ceo = effects({2001: .3, 2003: .1})
        to = effects({2001: .1, 2002: .9, 2003: .1})
        direct = effects({2001: .2, 2003: 0.})
        common = t._common_parent(ceo, to, direct)[t.GAP]
        self.assertAlmostEqual(common["ceo_minus_parent"] - common["to_minus_parent"], .1)
        self.assertLess(ceo["endpoints"][t.GAP]["estimate"] - to["endpoints"][t.GAP]["estimate"], 0)

    def test_same_mean_does_not_hide_swapped_pairs(self):
        ceo = effects({1000: .2, 1001: .3})
        to = effects({1000: .0, 1001: .0})
        with self.assertRaisesRegex(ValueError, "shared block"):
            t._common_parent(ceo, to, effects({1000: .3, 1001: .2}))
        with self.assertRaisesRegex(ValueError, "common successful pairs"):
            t._common_parent(ceo, to, effects({1000: .2}))

    def test_integer_counts_determine_group_gaps_and_event_boundaries(self):
        b = system_metrics()
        x = t._split_metrics(b, "L", 2000)
        self.assertEqual(x[t.GAP], Fraction(1, 50))
        y = {**x, t.BA: x[t.BA]+Fraction(1, 50), t.GAP: x[t.GAP]*2,
             "group_1_recall": x["group_1_recall"]+Fraction(1, 50)}
        self.assertTrue(t.events.compare(x, y, "joint_improvement"))
        self.assertFalse(t.events.compare(x, y, "recall_deterioration"))
        b["systems"]["L"]["endpoints"]["group_1.true_positive"]["block_values"]["2000"] += 1
        with self.assertRaisesRegex(ValueError, "confusion counts"):
            t._split_metrics(b, "L", 2000)

    def test_split_failure_cannot_keep_a_completed_value(self):
        b = system_metrics()
        b["inputs"]["L"]["2000"]["prediction_status"] = "blocked"
        with self.assertRaisesRegex(ValueError, "missing prediction"):
            t._split_metrics(b, "L", 2000)

    def test_shared_values_and_recall_groups_must_agree(self):
        x, y = effects({1000: .1}), effects({2000: .1})
        for r, why, seed, group in ((x, "positive_seeds", 1000, "triggered_by_seed"),
                                    (y, "positive_splits", 2000, "groups_by_split")):
            r.update(excluded={}, events={t.EVENTS[0]: {why: []},
                                         t.EVENTS[1]: {why: [seed], group: {str(seed): ["group_0_recall"]}}})
        t._shared(x, y)
        y["endpoints"][t.BA]["block_values"]["2000"] = None
        with self.assertRaisesRegex(ValueError, "difference"):
            t._shared(x, y)
        y["endpoints"][t.BA]["block_values"]["2000"] = .1
        y["events"][t.EVENTS[1]]["groups_by_split"]["2000"] = ["group_1_recall"]
        with self.assertRaisesRegex(ValueError, "recall group"):
            t._shared(x, y)

    @patch.object(t.stats, "verify_if_frozen")
    def test_fixed_draws_are_replayed_from_the_signed_differences(self, _):
        values = {1000: .5, 1001: -.25, 1002: .125}
        reference = t.stats.bootstrap_scalar_runs(values, dict.fromkeys(values, 0.), pairing="matched")
        e = effects(values)["endpoints"][t.BA]
        summary = {"metric_valid_pairs": 3, "left_mean_on_valid_pairs": .625, "right_mean_on_valid_pairs": .5,
                   "estimate": .125}
        original = {"headline": {t.BA: summary}, "matched_endpoints": {t.BA: summary}, "views": {}}
        for v in t.VIEWS["A"]:
            e[v] = {field: reference[field] for field in t.BOOT_FIELDS}
            original["views"][v] = {"endpoints": {t.BA: e[v]}}
        self.assertEqual(t._a_endpoint(t.BA, list(values), e, original)["estimate"], .125)
        e["fixed_test"]["interval"] = [-.7, .7]
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            t._a_endpoint(t.BA, list(values), e, original)


class ExportTests(unittest.TestCase):
    def test_full_precision_and_zero_recall_display(self):
        self.assertEqual(tables._recall_display(2.2204460492503132e-17), "0.00")
        self.assertNotEqual(tables._recall_display(-4.6e-7), "0.00")

    def test_verified_fixed_hidden_only_in_the_fixed_column(self):
        e = {v: {"interval": [0., 0.], "valid_replicates": 10000} for v in t.VIEWS["A"]}
        fixed = {"verified_fixed": True}
        self.assertEqual(tables._views(fixed, e, "fixed_test"), [None]*3)
        self.assertEqual(tables._views(fixed, e, "combined"), [0., 0., 10000])
        self.assertEqual(tables._views({"verified_fixed": False}, e, "fixed_test"), [0., 0., 10000])

    def test_missing_assignments_retained_and_shared_positions_labeled(self):
        row = {"contrast": "C5", "left": "L", "right": "R", "tag": "fixture"}
        source = {"file": "fixture", "sha256": "a"*64}
        for exp, ids in t.BLOCKS.items():
            counts = dict.fromkeys(tables.COUNTS, 0)
            entry = effects({s: .1 for s in ids[1:]})
            for e in entry["endpoints"].values():
                e["block_values"][str(ids[0])] = None
                e.update(left_mean=.6, right_mean=.5)
                for v in t.VIEWS[exp]:
                    e[v] = {"interval": [.1, .1], "valid_replicates": 10000}
            events = {k: {tables.HITS[exp]: [ids[1]], "numerator": 1, "evaluable": len(ids)-1} for k in t.EVENTS}
            events[t.EVENTS[1]][tables.GROUPS[exp]] = {str(ids[1]): ["group_0_recall"]}
            row[exp] = {**entry, "valid_only": True, "verified_fixed": False, "source": source,
                        "arms": {"L": counts, "R": counts}, "excluded": {str(ids[0]): {"L": "failed"}},
                        "recall": dict.fromkeys(t.RECALL, .1), "events": events}
        exports = tables._exports({"fixture": {"comparisons": [row], "sources": {"B": source}}})
        parsed = {k: list(csv.DictReader(StringIO(v), delimiter="\t")) for k, v in exports.items()}
        self.assertEqual(len(parsed[tables.MAIN]), 4)
        self.assertEqual(len(parsed[tables.FREQ]), 2)
        blocks = parsed[tables.TRIALS]
        self.assertEqual(len(blocks), 40)
        self.assertEqual([i for i, b in enumerate(blocks) if b["shared_s0_m0"] == "True"], [0, 30])
        for i in (0, 30):
            self.assertIn("failed", blocks[i]["unavailable"])
            self.assertEqual(blocks[i]["joint_improvement"], "")
            self.assertEqual(blocks[i+1]["group_0_recall_loss"], "True")
            self.assertEqual(blocks[i+1]["group_1_recall_loss"], "False")


if __name__ == "__main__":
    unittest.main()
