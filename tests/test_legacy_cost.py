"""Synthetic costs on the saved task inventory. No predictions or trained models required."""
import json
from pathlib import Path
import unittest

from scripts.legacy_cost import cost_report


ROOT = Path(__file__).resolve().parents[1]


class LegacyCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads((ROOT / "docs/phase2/legacy_bindings_2026-12-13.json").read_bytes())["tasks"]
        cls.nodes = {(t["dataset"], t["family"], t["rung"], t["legacy_seed"]): t["node_id"]
                     for t in cls.tasks}

    def measurement(self, dataset="adult", rung="historical", seed=42, **values):
        return {"node_id": self.nodes[dataset, "RF", rung, seed], "wall_seconds": 10.,
                "payload_bytes": 100, **values}

    def test_inventory_starts_unpriced_and_counts_aliases_once(self):
        report = cost_report(self.tasks, [])
        self.assertEqual(report["registered"], {"tasks": 600, "predictor_requests": 1760,
                                                "raw_ceo_requests": 1740, "raw_only_below_support": 480})
        self.assertEqual(report["registered"], report["unpriced_remaining"])
        self.assertEqual(report["projected_remaining"]["tasks"], 0)
        self.assertIsNone(report["measured"]["max_peak_bytes"])

    def test_successful_peer_maxima_are_independent_and_failed_costs_retained(self):
        records = [self.measurement(peak_bytes=80), self.measurement(seed=43, wall_seconds=7, payload_bytes=107),
                   self.measurement(seed=44, success=False, wall_seconds=90, payload_bytes=205, peak_bytes=120)]
        report = cost_report(self.tasks, records)
        self.assertEqual(report["measured"], {
            "tasks": 3, "unsuccessful_tasks": 1, "wall_seconds": 107., "payload_bytes": 412,
            "peak_samples": 2, "max_peak_bytes": 120, "predictor_requests": 9,
            "raw_ceo_requests": 9, "raw_only_below_support": 0})
        self.assertEqual(report["projected_remaining"], {
            "tasks": 2, "wall_seconds": 20., "payload_bytes": 214, "predictor_requests": 6,
            "raw_ceo_requests": 6, "raw_only_below_support": 0})
        self.assertEqual(report["strata"][0]["successful_seeds"], [42, 43])
        self.assertEqual(report["unpriced_remaining"]["tasks"], 595)
        self.assertEqual(report, cost_report(reversed(self.tasks), reversed(records)))
        json.dumps(report, allow_nan=False)

    def test_no_transfer_across_datasets_families_or_rungs(self):
        records = [self.measurement(rung="d18"), self.measurement("german", "separated_rng"),
                   self.measurement("compas", "separated_rng", success=False)]
        report = cost_report(self.tasks, records)
        self.assertEqual(report["projected_remaining"], {
            "tasks": 8, "wall_seconds": 80., "payload_bytes": 800, "predictor_requests": 16,
            "raw_ceo_requests": 12, "raw_only_below_support": 12})
        for field, value in report["registered"].items():
            self.assertEqual(value, sum(report[k][field] for k in
                                        ("measured", "projected_remaining", "unpriced_remaining")))

    def test_complete_store_has_no_remaining_work(self):
        records = [self.measurement(node_id=t["node_id"]) for t in self.tasks]
        report = cost_report(self.tasks, records)
        self.assertEqual(report["measured"]["tasks"], 600)
        self.assertEqual(report["measured"]["wall_seconds"], 6000)
        self.assertEqual(report["unpriced_remaining"]["tasks"], 0)
        self.assertEqual(report["projected_remaining"]["wall_seconds"], 0)
        self.assertEqual(report["projected_remaining"]["payload_bytes"], 0)

    def test_reject_duplicate_unknown_and_malformed_measurements(self):
        record = self.measurement()
        with self.assertRaisesRegex(ValueError, "Duplicate historical task"):
            cost_report([self.tasks[0]] * 2, [])
        with self.assertRaisesRegex(ValueError, "duplicate historical measurement"):
            cost_report(self.tasks, [record, record])
        for key, value in (("node_id", "other"), ("wall_seconds", float("nan")), ("wall_seconds", -1),
                           ("wall_seconds", True), ("peak_bytes", 0), ("payload_bytes", 3.5), ("success", 1)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                cost_report(self.tasks, [{**record, key: value}])


if __name__ == "__main__":
    unittest.main()
