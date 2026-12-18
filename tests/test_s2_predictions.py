"""S2 verifies adaptive candidates, legacy selection and strict comparator exclusions."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts import s2_predictions as s2


def example(n=50):
    ids = np.array([f"v{i}" for i in range(n * 2)])
    truth = np.tile([0, 1], n)
    validation = ids, truth, np.repeat([0, 1], n), ids
    systems = (*s2.COSTS, s2.FALLBACK)
    sources = {key: {"run_id": key, "node_id": key + "-node", "status": "success"} for key in systems}
    fields = {key: {"labels": truth.copy(), "scores": truth.astype(float)} for key in systems}
    return validation, sources, fields


class AdaptivePredictionTests(unittest.TestCase):
    def test_registered_costs_share_the_strict_parent_and_forest_fallback(self):
        ctx = {"dataset": "german", "training_seed": 1000}
        parent = {"node_id": "adb-fit", "context": ctx}
        pred = {"node_id": "adb", "context": ctx}
        forest = {"node_id": "rf", "context": ctx}
        nodes = {}
        for cost in s2.COSTS:
            fit = f"{cost}-fit"
            spec = {"method": "CEO", "parent_fit_id": "adb-fit", "parent_prediction_id": "adb",
                    "fit_partition": "validation", "fit_prediction_seed": 3000,
                    "parent_score_transform": "legacy_clip_0.001_0.999", "ceo_validity": "legacy_library_comparison",
                    "parameters": {"cost_constraint": cost, "threshold": .5}}
            nodes[fit] = {"node_id": fit, "kind": "postprocess_fit", "experiments": ["A"], "context": ctx,
                          "dependencies": ["adb"], "spec": spec}
            nodes[cost] = {"node_id": cost, "kind": "prediction", "experiments": ["A"], "context": ctx,
                           "dependencies": [fit], "spec": {"fitted_id": fit, "prediction_seed": 3000,
                                                            "partitions": ["validation", "test"]}}
        spec = {"policy": s2.POLICY, "candidates": {c: c for c in s2.COSTS}, "fallback_prediction_id": "rf",
                "support_min": 50, "accuracy_tolerance": 1e-9, "balanced_accuracy_min": .55,
                "positive_rate_interval": [.02, .98], "spd_round_digits": 4, "tie_order": list(s2.COSTS),
                "decision_partition": "validation", "dependency_requirement": "inspect_success_or_failure"}
        nodes["policy"] = {"node_id": "policy", "kind": "policy", "experiments": ["A"], "context": ctx,
                           "dependencies": [*s2.COSTS, "rf"], "spec": spec}
        self.enterContext(patch.object(s2, "TRAINING_SEEDS", (1000,)))
        self.enterContext(patch.object(s2.c5, "_selected_nodes",
                                      side_effect=lambda *a: {"german": {("ADB", 1000): (parent, pred)}}))
        self.enterContext(patch.object(s2.c4_predictions, "_selected_nodes",
                                      return_value={"german": {(s2.FALLBACK, 1000): ({}, forest)}}))
        cells, policies = s2._select(nodes, ["german"])
        self.assertEqual(policies["german"][1000]["node_id"], "policy")
        self.assertEqual(cells["german"]["weighted", 1000][0]["node_id"], "weighted-fit")
        for node, field, wrong in (("weighted-fit", "parent_score_transform", "none"),
                                   ("fpr-fit", "parent_fit_id", "other"), ("fnr-fit", "ceo_validity", "strict"),
                                   ("policy", "fallback_prediction_id", "lr"), ("weighted", "prediction_seed", 3001),
                                   ("policy", "tie_order", list(reversed(s2.COSTS)))):
            with self.subTest(node=node, field=field), self.assertRaises(ValueError):
                bad = deepcopy(nodes)
                bad[node]["spec"][field] = wrong
                s2._select(bad, ["german"])

    def test_invalid_mix_rates_remain_unmodified_and_have_no_derived_probability(self):
        groups, truth = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
        rates = s2._rates(np.array([.25, .1, .75, .9]), truth, groups, "fpr")
        self.assertEqual(rates["mix_rates"], {"0": 2., "1": 0.})
        self.assertTrue(rates["legacy_invalid_parameters"])
        state = s2.decision_state("CEO", rates)
        scores = np.array([.25, .1, .75, 1.])
        fields = {"extra_parent_scores": np.clip(scores, .001, .999),
                  "scores": np.array([.5, .5, .75, .999]), "labels": np.ones(4)}
        s2._replay_part(state, groups, scores, fields)
        with self.assertRaisesRegex(ValueError, "clipped"):
            s2._replay_part(state, groups, scores, {**fields, "extra_parent_scores": scores})
        with self.assertRaisesRegex(ValueError, "raw-rate"):
            s2._replay_part(state, groups, scores, {**fields, "extra_decision_probabilities": np.ones(4)})
        rates = s2._rates(np.full(4, .5), truth, groups, "weighted")
        self.assertEqual(rates["mix_rates"]["0"], "NaN")
        self.assertTrue(rates["legacy_invalid_parameters"])

    def test_quality_support_and_failed_candidate_are_distinct(self):
        validation, sources, fields = example()
        self.assertEqual(s2._decision(validation, fields, sources, {})["selected_constraint"], "fnr")
        sources["fnr"]["status"] = "failed"
        failures = {"fnr": {"message": "blocked"}}
        fields["fpr"]["labels"][:] = 0
        selected = s2._decision(validation, fields, sources, failures)
        self.assertEqual(selected["selected_constraint"], "weighted")
        self.assertEqual(selected["candidate_evaluations"]["fnr"]["failure"], failures["fnr"])
        fields["weighted"]["labels"][:] = 1
        selected = s2._decision(validation, fields, sources, failures)
        self.assertEqual(selected["triggers"], ["no_qualified_candidate"])
        validation, sources, fields = example(49)
        selected = s2._decision(validation, fields, sources, {})
        self.assertEqual(selected["triggers"], ["support"])
        self.assertEqual(selected["selected_run_id"], s2.FALLBACK)

    def test_selection_uses_four_decimal_spd_then_declared_tie_order(self):
        validation, sources, fields = example(20002)
        fields["fnr"]["labels"][0] = 1
        decision = s2._decision(validation, fields, sources, {})
        self.assertGreater(decision["candidate_evaluations"]["fnr"]["spd"], 0.)
        self.assertEqual(decision["candidate_evaluations"]["fnr"]["selection_abs_spd"], 0.)
        self.assertEqual(decision["selected_constraint"], "fnr")

    def test_failed_selected_fallback_carries_failure_identity(self):
        validation, sources, fields = example(49)
        sources[s2.FALLBACK]["status"] = "failed"
        outputs = {k: {"validation": fields[k]} for k in s2.COSTS}
        outputs[s2.FALLBACK] = None
        failures = {s2.FALLBACK: {"message": "blocked"}}
        decision = s2._decision(validation, fields, sources, failures)
        failures["policy"] = {"exception_type": "research.apply_policies.PolicySelectionError",
                              "diagnostics": {**decision, "failure_class": "implementation_or_input"}}
        policy = {"node_id": "n", "run_id": "policy", "status": "failed", "checksums": {"failure.json": "hash"}}
        roots = {s2.FALLBACK: {"run_id": "forest-fit"}}
        item, result = s2._policy_record(Path("."), 1000, policy, validation, sources, outputs, roots, failures)
        self.assertIsNone(result)
        self.assertEqual(item["root_failure"], roots[s2.FALLBACK])
        self.assertEqual(item["prediction_status"], "failed")
        failures["policy"]["diagnostics"]["selected_run_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "failure diagnostics"):
            s2._policy_record(Path("."), 1000, policy, validation, sources, outputs, roots, failures)

    def test_summary_separates_invalid_candidates_from_failures_and_selections(self):
        records = {cost: [{"training_seed": s, "legacy_invalid_parameters": s == 0, "prediction_status": "completed"}
                          for s in (0, 1)] for cost in s2.COSTS}
        records[s2.ADAPTIVE] = [{"training_seed": s, "selected_constraint": cost,
                                "selected_status": "success", "fallback_status": "success",
                                "support_gate": {"passed": True}, "triggers": []}
                               for s, cost in enumerate(("weighted", "fpr"))]
        summary = s2._summary(records)
        self.assertEqual(summary["invalid_rates"], 3)
        self.assertEqual(summary["selected_with_invalid_rates"], 1)
        self.assertEqual(summary["candidate_counts"]["weighted"]["failed_fits"], 0)
        self.assertEqual(summary["selected_constraints"], {"fnr": 0, "fpr": 1, "weighted": 1})

    def test_unknown_dataset_or_comparison_rejected_before_reading(self):
        with self.assertRaisesRegex(ValueError, "datasets"):
            list(s2.iter_s2_pairs("absent", ["german", "german"]))
        with self.assertRaisesRegex(ValueError, "comparison"):
            list(s2.iter_s2_pairs("absent", tags=["ceo-adb"]))
