"""Active guard verification checks validation-only gates, failures and selection provenance."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import ArtifactStore
from research.policies import SystemResult, ValidationOutput, choose_guard
from scripts import c7_predictions as reader


class C7PredictionTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([f"row-{n}" for n in range(100)])
        self.truth = np.tile([0, 1], 50)
        self.groups = np.repeat([0, 1], 50)
        self.validation = self.ids, self.truth, self.groups, self.ids
        self.candidate = {"node_id": "cand-node", "run_id": "cand-run", "status": "success"}
        self.fallback = {"node_id": "fb-node", "run_id": "fb-run", "status": "success"}

    def test_replay_matches_frozen_decisions_at_support_and_utility_boundaries(self):
        for t, actual_labels in ((0, np.ones(100, dtype=int)), (50, self.truth), (100, self.truth)):
            with self.subTest(threshold=t):
                def validation(labels):
                    return ValidationOutput(self.ids, self.truth, self.groups, labels, labels.astype(float), "outcome_probability")
                frozen = choose_guard(SystemResult("cand-run", "success", validation(actual_labels)),
                                      SystemResult("fb-run", "success", validation(self.truth)), t)
                got = reader._decision(t, self.validation, actual_labels, self.candidate, self.fallback, {})
                self.assertEqual(got, frozen.diagnostics)
                if t == 0:
                    self.assertEqual(got["triggers"], ["balanced_accuracy", "prediction_positive_rate"])
                    self.assertFalse(got["gates"]["support"]["enabled"])
                elif t == 50:
                    self.assertEqual(got["selected_role"], "candidate")
                else:
                    self.assertEqual(got["triggers"], ["support"])

    def test_failed_candidate_still_has_validation_support_from_successful_fallback(self):
        candidate = {**self.candidate, "status": "failed"}
        failures = {"cand-run": {"message": "failed fit"}}
        got = reader._decision(100, self.validation, None, candidate, self.fallback, failures)
        self.assertEqual(got["triggers"], ["support", "candidate_failed"])
        self.assertEqual(got["gates"]["support"]["value"], 50)
        self.assertEqual(got["candidate_failure"], failures["cand-run"])
        self.assertEqual(got["selected_run_id"], "fb-run")
        receipts = [{"candidate_status": "failed", "fallback_status": "success", "selected_status": "success",
                     "selected_role": got["selected_role"], "triggers": got["triggers"], "gates": got["gates"]}]
        summary = reader._policy_summary(100, receipts)
        self.assertTrue(summary["structural_support_rejection"])
        self.assertEqual(summary["fallback_rate"], 1.0)
        self.assertEqual(summary["failed_candidates"], 1)
        self.assertIsNone(summary["fallback_wilson95"])

    def test_policy_failure_counts_as_attempted_and_names_the_actual_failed_fallback(self):
        fallback = {**self.fallback, "status": "failed"}
        failures = {"fb-run": {"message": "fallback failed"}}
        cand_fields = {"validation": {"labels": np.ones_like(self.truth)}}
        decision = reader._decision(0, self.validation, cand_fields["validation"]["labels"], self.candidate, fallback, failures)
        failures["guard-run"] = {"exception_type": "research.apply_policies.PolicySelectionError",
                                 "diagnostics": {**decision, "failure_class": "implementation_or_input"}}
        roots = {"fb-run": {"run_id": "failed-fallback-fit"}}
        receipt, result = reader._guard_record(Path("."), 1000, 0, {"node_id": "guard-node"},
            {"run_id": "guard-run", "status": "failed", "checksums": {"failure.json": "hash"}}, self.validation,
            {reader.CANDIDATE: self.candidate, reader.FALLBACK: fallback},
            {reader.CANDIDATE: cand_fields, reader.FALLBACK: None}, roots, failures)
        self.assertIsNone(result)
        self.assertEqual(receipt["root_failure"], roots["fb-run"])
        counts = reader.c5._counts([receipt])
        self.assertEqual((counts["attempted"], counts["failed"], counts["blocked"]), (1, 1, 0))
        self.assertEqual(receipt["selected_run_id"], fallback["run_id"])

    def test_guard_must_copy_entire_selected_prediction_payload(self):
        with TemporaryDirectory() as tmp:
            store = ArtifactStore(tmp)
            def save(name, extra):
                return store.complete(store.start({"fixture": name}), elapsed_seconds=0, metrics={}, resolved_params={},
                                      diagnostics={}, predictions={"test_scores": [.2,.8], "validation_extra_parent_scores": extra})
            source = save("source", [.1,.9])
            good = save("copied", [.1,.9])
            reader._verify_copy(store.root, good, source)
            changed = save("changed-validation", [.9,.1])
            with self.assertRaisesRegex(ValueError, "differ from its selected source"):
                reader._verify_copy(store.root, changed, source)

    def test_policy_selection_excludes_off_and_lr_fallback_and_rejects_wrong_context(self):
        ctx = {"training_seed": 1000}
        cand = {"node_id": "ceo", "context": ctx}
        rf = {"node_id": "rf", "context": ctx}
        expected = {"policy": "guard", "threshold": 25, "candidate_prediction_id": "ceo", "fallback_prediction_id": "rf",
                    "decision_partition": "validation", "dependency_requirement": "inspect_success_or_failure",
                    "accuracy_min": "validation_majority", "balanced_accuracy_min": .55, "positive_rate_interval": [.02,.98]}
        guard = {"node_id": "g25", "kind": "policy", "experiments": ["A"], "context": ctx, "dependencies": ["ceo", "rf"], "spec": expected}
        nodes = {"g25":guard, "off":{**guard, "spec": {**expected, "threshold":"off", "fallback_prediction_id":None}},
                 "alternate":{**guard, "spec":{**expected, "fallback_prediction_id":"lr"}}}
        def base(*args): return {"german": {(reader.CANDIDATE, 1000): ({},cand)}}
        with patch.object(reader, "TRAINING_SEEDS", [1000]), patch.object(reader.c5, "_selected_nodes", side_effect=base), patch.object(
                reader.c4_predictions, "_selected_nodes", return_value={"german":{(reader.FALLBACK, 1000): ({},rf)}}):
            _, selected = reader._select(nodes, ["german"], [25])
            self.assertEqual(selected, {"german":{(25,1000):guard}})
            guard["context"] = {"training_seed":1001}
            with self.assertRaisesRegex(ValueError, "incompatible C7"):
                reader._select(nodes, ["german"], [25])
