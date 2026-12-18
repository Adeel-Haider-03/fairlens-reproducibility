"""Regression checks against the masked bootstrap pilot and its bound experiment A graph."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from scripts.campaign_statistics_cost import statistics_cost


class CampaignStatisticsCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.pilot_dir = root / "docs/phase2/bootstrap_2026-11-21"
        cls.pilot = json.loads((cls.pilot_dir / "runtime_memory_storage_pilot.json").read_bytes())
        manifest_path = root / "data/prepared/campaign/manifest-0b2a403dd197c243.json"
        cls.manifest = json.loads(manifest_path.read_bytes())

    def test_rejects_wrong_checksum_for_dataset_timing(self):
        altered = deepcopy(self.pilot)
        altered["cells"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "cell checksum differs"):
            statistics_cost(self.manifest, altered, self.pilot_dir)

    def test_rejects_missing_guard_arm_at_one_seed(self):
        nodes = self.manifest["nodes"]
        index = {n["node_id"]: n for n in nodes}
        for n in nodes:
            if (n["kind"] == "policy" and n["spec"].get("threshold") == 50
                    and "A" in n["experiments"] and n["context"]["dataset"] == "german"
                    and n["context"]["training_seed"] == 1029):
                fallback = index[n["spec"]["fallback_prediction_id"]]
                if index[fallback["spec"]["fitted_id"]]["spec"]["system"] == "RW-RF":
                    target = n["node_id"]
                    break
        else:
            self.fail("The bound German RW-RF guard fixture is absent")
        altered = {**self.manifest, "nodes": [n for n in nodes if n["node_id"] != target]}
        with self.assertRaisesRegex(ValueError, "Incomplete bound A comparison: german, guard-RW-RF-50"):
            statistics_cost(altered, self.pilot, self.pilot_dir)

    def test_contrast_counts_and_scaling_preserve_both_views_and_overlapping_scenarios(self):
        result = statistics_cost(self.manifest, self.pilot, self.pilot_dir)
        # Published total across four datasets and two views at three seeds.
        observed = 112.30234130000463
        self.assertAlmostEqual(result["observed_seconds_for_eight_pilot_calls"], observed)
        groups = result["a_contrast_groups"]
        self.assertEqual(len({tuple(pair) for group in groups.values() for pair in group}), 39)
        scenario = result["a_linear_time_scenarios"]
        self.assertEqual(scenario["nonpolicy_contrasts_per_dataset"], 31)
        self.assertEqual(scenario["with_four_active_rw_rf_guards_contrasts_per_dataset"], 39)
        self.assertAlmostEqual(scenario["one_contrast_across_four_datasets_seconds"], 10 * observed)
        self.assertAlmostEqual(scenario["nonpolicy_30_seed_seconds_across_four_datasets"], 310 * observed)
        self.assertAlmostEqual(scenario["with_four_active_rw_rf_guards_30_seed_seconds_across_four_datasets"],
                               390 * observed)
        self.assertIsNone(result["full_statistics_seconds"])
