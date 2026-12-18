import json
from pathlib import Path
import unittest

from scripts.campaign_training_cost import estimate_controlled_stages, F_BASIS, _unit_seconds


ROOT = Path(__file__).resolve().parents[1]


class ControlledStageProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(path):
            return json.loads((ROOT / path).read_text(encoding="utf-8"))
        pilot = read("docs/phase2/representative_seed_timing_2026-11-21.json")
        manifest = read("data/prepared/campaign/manifest-0b2a403dd197c243.json")
        cls.estimate = estimate_controlled_stages(manifest, pilot)
        cls.stages = pilot["stages"]

    def test_observed_times_are_fixed_in_each_scenario(self):
        total = self.estimate["total"]
        self.assertEqual(total["observed"], len({s["node_id"] for s in self.stages}))
        self.assertAlmostEqual(total["observed_seconds"],
                               sum(s["saved_stage_elapsed_seconds"] for s in self.stages), places=8)
        self.assertEqual(self.estimate["audited_stage_records"]["reused"]["count"], 2)
        for level in ("min", "central", "max"):
            self.assertAlmostEqual(total["from_scratch_seconds"][level],
                                   total["observed_seconds"] + total["projected_remaining_seconds"][level])

    def test_subtotals_reconcile_and_uncertainty_is_ordered(self):
        total = self.estimate["total"]
        self.assertEqual(total["registered"], 32468)
        for section in ("by_kind", "by_dataset", "by_basis"):
            cells = self.estimate[section].values()
            self.assertEqual(sum(cell["registered"] for cell in cells), total["registered"])
            for level in ("min", "central", "max"):
                self.assertAlmostEqual(sum(cell["from_scratch_seconds"][level] for cell in cells),
                                       total["from_scratch_seconds"][level])
        for row in self.estimate["strata"]:
            cost = row["projected_remaining_seconds"]
            self.assertLessEqual(cost["min"], cost["central"])
            self.assertLessEqual(cost["central"], cost["max"])

    def test_unmeasured_variants_are_identifiable(self):
        f_rows = [r for r in self.estimate["strata"] if r["basis_for_projection"] == F_BASIS]
        self.assertEqual(sum(r["registered"] for r in f_rows), 320)
        self.assertEqual(sum(r["registered"] for r in f_rows if r["factor"] == 3), 200)
        self.assertTrue(all(r["observed"] == 0 and r["kind"] == "fit" for r in f_rows))
        base = self.estimate["excluding_unmeasured_F_predictors"]["from_scratch_seconds"]
        scenario = self.estimate["by_basis"][F_BASIS]["from_scratch_seconds"]
        for level in ("min", "central", "max"):
            self.assertAlmostEqual(base[level] + scenario[level], self.estimate["total"]["from_scratch_seconds"][level])

    def test_future_success_cost_does_not_use_dependency_failure_durations(self):
        peers = [r for r in self.estimate["strata"] if r["basis_for_projection"].startswith("german_baseline_RF")]
        self.assertEqual(sum(r["observed_failed"] for r in peers), 6)
        for row in peers:
            self.assertEqual(row["source_system"], "RW-RF")
            self.assertGreater(row["source_successes"], 0)
            self.assertIn(row["kind"], ("postprocess_fit", "prediction"))
            self.assertEqual(row["dataset"], "german")

    def test_repeated_first_seed_does_not_dominate_the_central_time(self):
        samples = [{"training_seed": seed, "saved_stage_elapsed_seconds": duration}
                   for seed, duration in [(1000, 1), (1000, 1), (1000, 20), (1001, 4), (1002, 6)]]
        self.assertEqual(_unit_seconds(samples), {"min": 1, "central": 4, "max": 20})
