"""Experiment A sensitivity pairing, marginal populations, cache identity and display."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import paired_statistics, reliability_events, sensitivity_a as driver
from scripts.sensitivity_tables import render_detail, render_overview
from tests.test_reproduce_c1 import TRUTH, run


SEEDS = (1000, 1001, 1002)
REGISTRATION = {"manifest_id": "test", "snapshot": {"sha256": "test"}, "plan": {"version": "test"}}


def example(contrast="S2", failed=(1001,)):
    adaptive = contrast == "S2"
    tag = "adaptive-ceo" if adaptive else "guard-0"
    lhs, rhs = driver.ARMS[contrast][tag]
    account = {"manifest_id": "test", "test_rows": 4, "test_entities": 4, "inputs": [], "arms": {},
               "paired_seeds": sorted(set(SEEDS) - set(failed)), "excluded_seeds": list(failed),
               "seed_stability": {}, "guard_events": {}, "policies": {}}
    arms = []
    for name in (lhs, rhs):
        completed = []
        for s in SEEDS:
            item = {"system": name, "training_seed": s, "prediction_run_id": f"{name}-{s}",
                    "prediction_status": "completed", "fit_status": "success"}
            if s in failed and name == rhs:
                item.update(prediction_status="blocked", fit_status="failed", fit_failure_class="numerical",
                            root_failure={"run_id": f"root-{s}", "stage": "postprocess_fit",
                                          "exception_type": "Numerical", "message": "invalid mix"})
            else:
                completed.append(run(name, s, TRUTH if name == rhs or s == 1000 else 1 - TRUTH))
            account["inputs"].append(item)
        arms.append(completed[::-1])
        account["arms"][name] = driver.s1_predictions.c5._counts(
            [i for i in account["inputs"] if i["system"] == name])
        account["seed_stability"][name] = {
            "training_seeds_observed": len(completed), "training_seed_insensitivity_verified": False,
            "distinct_decision_vectors": len({r.decisions.tobytes() for r in completed}),
            "distinct_score_vectors": len({r.scores.tobytes() for r in completed})}
        if not adaptive or name == lhs:
            event = reliability_events.event(dict.fromkeys(SEEDS, False))
            no_trials = reliability_events.event(dict.fromkeys(SEEDS, "not selected"))
            account["guard_events"][name] = {
                "acceptance": event, "fallback": reliability_events.event(dict.fromkeys(SEEDS, True)),
                "deterioration": {**no_trials, "triggered_by_seed": {}}, "selected_fallback_failure": event}
            account["policies"][name] = {"threshold": 0, "failed_candidates": 0, "fallback_selected": 3,
                                         "structural_support_rejection": False}
    if adaptive:
        costs = ("fnr", "fpr", "weighted")
        count = dict(account["arms"][lhs], invalid_rates=1, selected_with_invalid_rates=0)
        account["policy"] = {"structural_support_rejection": True, "fallback_selected": 3,
                             "selected_constraints": dict.fromkeys(costs, 0), "invalid_rates": 3,
                             "candidate_counts": dict.fromkeys(costs, count), "selected_with_invalid_rates": 0}
    binding = driver._binding(contrast, "german", tag, account, REGISTRATION, {"script": "v1"})
    return binding, *arms


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(driver.reader, "TRAINING_SEEDS", SEEDS))
        self.enterContext(patch.object(driver.c6_predictions, "TRAINING_SEEDS", SEEDS))
        self.enterContext(patch.object(paired_statistics, "verify_if_frozen"))

        def small(*args, **options):
            self.assertEqual((options["replicates"], options["seed"]), (10_000, 4000))
            options["replicates"] = 32
            return paired_statistics.bootstrap_runs(*args, **options)

        self.enterContext(patch.object(driver, "bootstrap_runs", side_effect=small))
        self.enterContext(patch.object(driver.reproduce, "bootstrap_runs", side_effect=small))

    def test_matching_survives_reordering_and_excludes_only_failed_comparator_pairs(self):
        binding, left, right = example()
        result = driver.analyze(binding, left, right[::-1])
        self.assertTrue(result["valid_only_due_to_run_failures"])
        self.assertEqual(result["different_test_decisions_seeds"], [1002])
        self.assertEqual(result["views"]["combined"]["matched_block_ids"], [1000, 1002])
        self.assertEqual(result["headline"]["balanced_accuracy"]["estimate"], -.5)
        for record in (result, *result["systems"].values()):
            self.assertEqual(set(record["views"]["fixed_test"]["endpoints"]), set(driver.ALL_ENDPOINTS))
            self.assertEqual(set(record["views"]["combined"]["endpoints"]), set(driver.reproduce.HEADLINES))
        adaptive = result["systems"][result["left"]]
        self.assertEqual(adaptive["descriptives"]["balanced_accuracy"]["completed"], 3)
        self.assertAlmostEqual(adaptive["descriptives"]["balanced_accuracy"]["mean_on_valid_runs"], 1/3)
        self.assertEqual(result["systems"][result["right"]]["descriptives"]["balanced_accuracy"]["completed"], 2)
        table = render_detail(result, "result.json")
        self.assertIn("Valid-only comparison", table)
        self.assertIn("1001", table)
        self.assertIn("](result.json)", table)
        self.assertIn("forces fallback", table)
        self.assertIn("| German Credit | 0 | 0 | 0 | 3 | 3/9 | 0 |", render_overview("S2", [result]))

    def test_zero_and_one_pair_leave_intervals_unavailable(self):
        for missing in (SEEDS, SEEDS[:2]):
            output = driver.analyze(*example(failed=missing))
            self.assertEqual(output["views"], {})
            self.assertEqual(output["headline"]["balanced_accuracy"]["estimate"], None if len(missing) == 3 else -1)
            self.assertIn("Valid-only", render_detail(output, "test.json"))

    def test_same_decisions_with_different_scores_are_distinguished(self):
        binding, left, right = example("S1", failed=())
        left = [replace(r, decisions=TRUTH, scores=np.where(TRUTH, .8, .2)) for r in left]
        binding["accounting"]["seed_stability"][binding["left"]].update(distinct_score_vectors=1, distinct_decision_vectors=1)
        report = driver.analyze(binding, left, right)
        self.assertEqual(report["different_test_decisions_seeds"], [])
        self.assertEqual(report["different_test_scores_seeds"], list(SEEDS))
        self.assertEqual(report["views"]["combined"]["endpoints"]["balanced_accuracy"]["interval"], [0., 0.])
        self.assertGreater(report["matched_endpoints"]["brier_score"]["estimate"], 0.)
        self.assertIn("LR guard minus the RF guard", render_overview("S1", [report]))
        self.assertIn("τ = 0", render_detail(report, "test.json"))

    def test_refuses_misaligned_ids_unverified_invariance_and_wrong_seed_counts(self):
        binding, left, right = example()
        with self.assertRaisesRegex(ValueError, "population"):
            driver.analyze(binding, left, [replace(right[0], groups=1-right[0].groups), right[1]])
        with self.assertRaisesRegex(ValueError, "receipts"):
            driver.analyze(binding, left, right + right[:1])
        binding["accounting"]["seed_stability"][binding["right"]]["training_seed_insensitivity_verified"] = True
        with self.assertRaisesRegex(ValueError, "forced"):
            driver.analyze(binding, left, right)
        binding["accounting"]["paired_seeds"] = list(SEEDS)
        with self.assertRaisesRegex(ValueError, "Sensitivity pairs"):
            driver.analyze(binding, left, right)

    def test_cache_matches_serialized_seed_keys_but_refuses_replaced_inputs_or_bytes(self):
        binding, left, right = example()
        report = driver.analyze(binding, left, right)
        directory = Path(self.enterContext(TemporaryDirectory()))
        content = json.dumps(report, allow_nan=False).encode()
        target = directory / f"test-{sha256(content).hexdigest()[:16]}.json"
        target.write_bytes(content)
        cached = driver.reproduce.existing_evidence
        self.assertEqual(cached(directory, "test", binding)[1], target.name)
        modified = deepcopy(binding)
        modified["accounting"]["inputs"][0]["prediction_run_id"] = "different"
        self.assertEqual(cached(directory, "test", modified), (None, None))
        target.write_bytes(content + b" ")
        self.assertEqual(cached(directory, "test", binding), (None, None))
