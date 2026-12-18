"""Verify that the C7 overview agrees with the guard's two sources on every seed."""
import unittest

from scripts import c1_overview
from scripts.c7_predictions import CANDIDATE, FALLBACK


class GuardOverviewTests(unittest.TestCase):
    def setUp(self):
        seeds = list(range(1000, 1030))
        self.arms = ("Guard[50]", CANDIDATE)
        sources = {label: [{"system": label, "training_seed": seed,
                            "prediction_node_id": f"{label}-{seed}-node", "prediction_run_id": f"{label}-{seed}-run",
                            "prediction_status": "blocked" if label == CANDIDATE and seed == 1000 else "completed"}
                           for seed in seeds] for label in (CANDIDATE, FALLBACK)}
        decisions = {}
        for i, seed in enumerate(seeds):
            choice = {"selected_role": "fallback", "prediction_status": "completed",
                      "gates": {"support": {"value": 38}}}
            for role, label in (("candidate", CANDIDATE), ("fallback", FALLBACK), ("selected", FALLBACK)):
                for field in ("node_id", "run_id"):
                    choice[f"{role}_{field}"] = sources[label][i][f"prediction_{field}"]
            decisions[seed] = choice
        self.receipts = {self.arms[0]: decisions, CANDIDATE: {r["training_seed"]: r for r in sources[CANDIDATE]}}
        self.counts = {"policy_sources": sources, "paired_seeds": seeds[1:], "excluded_seeds": seeds[:1],
                       "policy": {"threshold": 50, "candidate": CANDIDATE, "fallback": FALLBACK,
                                  "decisions": 30, "candidate_selected": 0, "fallback_selected": 30}}

    def check(self):
        return c1_overview._guard_selection("comparison.md", self.counts, self.arms, self.receipts)

    def test_failed_candidate_counts_as_a_policy_decision(self):
        self.assertEqual(self.check(), (50, (38, 0, 30)))

    def test_rejects_wrong_copy_even_on_excluded_seed(self):
        self.receipts[self.arms[0]][1000]["selected_run_id"] = "other"
        with self.assertRaisesRegex(ValueError, "selected prediction"):
            self.check()

    def test_rejects_counts_that_include_failed_candidate(self):
        self.counts["paired_seeds"].insert(0, 1000)
        with self.assertRaisesRegex(ValueError, "matched seed counts"):
            self.check()
