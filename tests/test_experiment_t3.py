"""Check T3 accounting, parentage and display rules with small synthetic records."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import experiment_t3 as t3, t3_pairs as pairs, t3_scores as scores, t3_tables as tables


def comparisons():
    return {("C3", tag): {
        design: {"endpoints": {k: {"block_values": {str(s): value for s in roster}}
                               for k in (pairs.BA, pairs.GAP)}}
        for design, roster in (("A", pairs.SEEDS), ("B", pairs.SPLITS))}
        for tag, value in (("rrs-urs", .125), ("rrs-adb", .375), ("urs-adb", .25))}


class BlockTests(unittest.TestCase):
    def test_shared_cell_counted_once_per_inventory_and_in_both_designs(self):
        self.assertEqual((len(t3.CELLS), len(t3.FIT_KEYS), len(t3.LINK_KEYS)), (39, 624, 234))
        for s, m, flags in [(2000, 1000, [True, True]), (2001, 1000, [False, True]), (2000, 1029, [True, False])]:
            self.assertEqual(tables._cell("adult", {"split_seed": s, "training_seed": m})[3:], flags)

    def test_duplicate_or_missing_system_rejected(self):
        rows = [dict(split_seed=2000, training_seed=1000, system=n) for n in ("B-LR", "RW-LR")]
        expected = {(2000, 1000, n) for n in ("B-LR", "RW-LR")}
        self.assertEqual(t3._index(rows, "system", expected).keys(), expected)
        for invalid in (rows[1:], rows + rows[:1], rows[:1]*2):
            with self.assertRaisesRegex(ValueError, "missing or duplicate"):
                t3._index(invalid, "system", expected)

    def test_equal_means_do_not_excuse_wrong_per_block_differences(self):
        for exp, first in (("A", 1001), ("B", 2001)):
            rows = comparisons()
            pairs._check_identities(rows)
            blocks = rows["C3", "urs-adb"][exp]["endpoints"][pairs.GAP]["block_values"]
            blocks[str(first)] += .125
            blocks[str(first+1)] -= .125
            with self.assertRaisesRegex(ValueError, "every block"):
                pairs._check_identities(rows)

    def test_reference_must_match_even_when_each_design_satisfies_identity(self):
        rows = comparisons()
        for tag in ("rrs-urs", "rrs-adb"):
            rows["C3", tag]["B"]["endpoints"][pairs.BA]["block_values"]["2000"] += .125
        with self.assertRaisesRegex(ValueError, "s0/m0"):
            pairs._check_identities(rows)


class ParentTests(unittest.TestCase):
    def setUp(self):
        self.source = dict(system="B-LR", fit_run_id="a"*64, prediction_run_id="b"*64,
                           fit_node_id="c"*64, prediction_node_id="d"*64)
        self.child = {"parent_"+k: v for k, v in self.source.items() if k != "system"}
        self.child.update(system="CEO(B-LR)", fit_run_id="e"*64, prediction_run_id="f"*64,
                          prediction_status="blocked", fit_status="failed", root_failure={"run_id": "e"*64},
                          fit_failure_sha256="1"*64, failure_sha256="2"*64)

    def test_parent_reference_includes_fit_and_prediction(self):
        for key in ("parent_fit_run_id", "parent_prediction_run_id", "parent_fit_node_id", "parent_prediction_node_id"):
            with self.assertRaisesRegex(ValueError, "different fitted parent"):
                scores._child(None, "CEO", self.source, None, None, {**self.child, key: "9"*64})

    def test_status_and_artifact_hashes_are_both_required(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for kind, digest in (("fit", "fit_failure_sha256"), ("prediction", "failure_sha256")):
                run = self.child[kind+"_run_id"]
                base = folder / run
                base.mkdir()
                raw = json.dumps(dict(status="failed", run_id=run, checksums={"failure.json": self.child[digest]})).encode()
                (base / "status.json").write_bytes(raw)
                (base / "status.sha256").write_text(sha256(raw).hexdigest(), encoding="ascii")
            self.assertEqual(len(scores._post_rows(folder, self.child)), 2)
            with self.assertRaisesRegex(ValueError, "failure digest"):
                scores._post_rows(folder, {**self.child, "failure_sha256": "0"*64})
            (base / "status.json").write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "inconsistent postprocessor status"):
                scores._post_rows(folder, self.child)

    def test_failure_requires_strict_invalid_mix_and_its_own_dependency(self):
        def check(rate=1.1, reason="dependency", root="e"*64):
            item = {**self.child, "root_failure": {"run_id": root}}
            fit = {"run_id": item["fit_run_id"], "status": "failed"}
            diagnostics = [{"diagnostics": {"failure_class": "numerical", "mix_rates": {"0": 0, "1": rate}}},
                           {"diagnostics": {"failure_class": reason}}]
            with patch.object(scores, "_post_rows", return_value=(fit, {})), \
                    patch.object(scores.c5, "_checked_json", side_effect=diagnostics):
                return scores._child(None, "CEO", self.source, None, None, item)
        self.assertEqual(check()["mix_rates"]["1"], 1.1)
        for args in ({"rate": 1.0}, {"reason": "numerical"}, {"root": "0"*64}):
            with self.assertRaisesRegex(ValueError, "Unexplained"):
                check(**args)

    def test_success_checks_fitted_validation_receipt(self):
        item = {**self.child, "prediction_status": "completed", "predictions_sha256": "7"*64,
                "scored_validation_sha256": "3"*64}
        parent = {"test": {"labels": np.array([1, 0, 1])}}

        def replay(*args):
            args[-1]["scored_validation_sha256"] = "3"*64
            return {"test": {"labels": np.array([1, 1, 0])}}

        with patch.object(scores, "_post_rows", return_value=({"status": "success"}, {})), \
                patch.object(scores.c5, "_child_output", side_effect=replay):
            result = scores._child(None, "CEO", self.source, parent, None, item)
            self.assertEqual(result["changed_test_labels"], 2)
            item["scored_validation_sha256"] = "4"*64
            with self.assertRaisesRegex(ValueError, "validation input"):
                scores._child(None, "CEO", self.source, parent, None, item)


class ExportTests(unittest.TestCase):
    def test_weight_routes_separate_fitting_from_two_kinds_of_sampling(self):
        for route, systems in (("sample_weight", ("RW-LR", "RW-RF", "RW-XGBoost", "RW-LightGBM")),
                               ("weighted_sampler", ("RW-TabNet",)), ("signed_cost_oracle", ("EG-LR", "EG-RF")),
                               ("weighted_rows", ("RRS-ADB",)), ("uniform_rows", ("URS-ADB",)),
                               ("original_rows", ("B-TabNet", "NN", "ADB"))):
            self.assertEqual({tables._route(n) for n in systems}, {route})

    def test_events_intersect_actual_blocks(self):
        item = {"verified_fixed": False, "events": {
            name: {"numerator": 2, "evaluable": 10, "positive_splits": hits}
            for name, hits in zip(tables.EVENTS, ([2000, 2003], [2003, 2006]))}}
        self.assertEqual(tables._event_cells(item, "B"), ["2/10", "2/10", "1/10"])

    def test_invariant_path_has_one_event_and_no_fixed_test_interval(self):
        interval = {"interval": [-.1, .2], "valid_replicates": 10000}
        item = {"verified_fixed": True,
                "endpoints": {pairs.BA: {"fixed_test": interval, "combined": interval}},
                "events": {k: {"single_value": v, "positive_seeds": list(pairs.SEEDS) if v else []}
                           for k, v in zip(tables.EVENTS, (True, False))}}
        self.assertEqual(tables._event_cells(item, "A"), ["Yes", "No", "No"])
        self.assertEqual(tables._view(item, pairs.BA, "fixed_test"), [None]*3)
        self.assertEqual(tables._view(item, pairs.BA, "combined"), [-.1, .2, 10000])
        self.assertEqual(tables._view(item, pairs.BA, "split"), [None]*3)

    def test_report_rejects_a_short_draw_even_with_correct_file_count(self):
        split = {"training_rows": 4, "source_group_label_counts": {"a0_y0": 4}, "weights": {"count": 4},
                 "sampling": {"sampler_seed": 5000, "uniform": {"distinct_rows": 3, "repeat_draws": 0}}}
        reg = dict(snapshot="s", manifest_id="m", environment_id="e")
        report = dict(dataset="adult", table="T3", manifest_id="m", environment_id="e", analysis_snapshot="s",
                      sampler_seed=5000, prediction_seed=3000, fixture=dict(stages_verified=37, synthetic=True),
                      representation_draws=dict(checked_training_files=80), parent_links=[],
                      weight_audit=dict(fits=[], splits={str(s): split for s in pairs.SPLITS}))
        with patch.object(t3, "FIT_KEYS", set()), patch.object(t3, "LINK_KEYS", set()):
            with self.assertRaisesRegex(ValueError, "training size"):
                tables._validate("adult", report, reg)


if __name__ == "__main__":
    unittest.main()
