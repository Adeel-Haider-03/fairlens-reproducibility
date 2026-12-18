"""S1 guard identity, paired validation choices, failures and forced fallback checks."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import s1_predictions as reader
from scripts.paired_statistics import PredictionRun


class S1PredictionTests(unittest.TestCase):
    def setUp(self):
        self.validation = (np.array(["a", "b", "c", "d"]), np.array([1, 0, 1, 0]),
                           np.array([0, 0, 1, 1]), np.array(["a", "b", "c", "d"]))

    def test_alternate_must_preserve_main_candidate_context_and_gates(self):
        context = {"training_seed": 1000}
        def prediction(name):
            return {}, {"node_id": name, "context": context}
        def policy(fallback):
            spec = {"candidate_prediction_id": "candidate", "fallback_prediction_id": fallback,
                    "policy": "guard", "threshold": 25, "balanced_accuracy_min": .55}
            return {"kind": "policy", "experiments": ["A"], "node_id": f"guard-{fallback}",
                    "spec": spec, "context": context, "dependencies": ["candidate", fallback]}
        main = {"german": {(reader.CANDIDATE, 1000): prediction("candidate"),
                           ("RW-RF", 1000): prediction("RF")}}
        forest = {"german": {(25, 1000): policy("RF")}}
        logistic = {"german": {("RW-LR", 1000): prediction("LR")}}
        self.enterContext(patch.object(reader, "TRAINING_SEEDS", [1000]))
        self.enterContext(patch.object(reader.c7, "_select", return_value=(main, forest)))
        self.enterContext(patch.object(reader.c4, "_selected_nodes", return_value=logistic))
        _, guards = reader._select({"lr": policy("LR")}, ["german"], [25])
        self.assertEqual(guards["german"]["RW-LR", 25, 1000], policy("LR"))
        self.assertEqual(guards["german"]["RW-RF", 25, 1000], policy("RF"))
        for change in ({"candidate_prediction_id": "other"}, {"balanced_accuracy_min": .54}, {"threshold": 25.0}):
            altered = policy("LR")
            altered["spec"].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "S1"):
                reader._select({"lr": altered}, ["german"], [25])
        with self.assertRaisesRegex(ValueError, "duplicate S1"):
            reader._select({"lr": policy("LR"), "copy": policy("LR")}, ["german"], [25])
        logistic["german"]["RW-LR", 1000][1]["context"] = {"training_seed": 1001}
        with self.assertRaisesRegex(ValueError, "fallback context"):
            reader._select({"lr": policy("LR")}, ["german"], [25])

    def test_replays_logistic_copy_despite_a_failed_raw_candidate(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "policy"
        path.mkdir()
        candidate = {"run_id": "candidate", "node_id": "ceo", "status": "failed"}
        fallback = {"run_id": "fallback", "node_id": "lr", "status": "success"}
        failures = {"candidate": {"message": "blocked by failed CEO fit"}}
        roots = {"candidate": {"run_id": "ceo-fit"}}
        outputs = {reader.CANDIDATE: None, "RW-LR": {"test": {"labels": self.validation[1]}}}
        sources = {reader.CANDIDATE: candidate, "RW-LR": fallback}
        node = {"node_id": "policy-node", "dependencies": ["ceo", "lr"]}
        expected = reader.c7._decision(0, self.validation, None, candidate, fallback, failures)
        diag = {**expected, "predictions_copied_from": "fallback", "test_access_after_selection": True,
                "score_semantics": {"test": "outcome_probability", "validation": "outcome_probability"}}
        params = {"selection_rule": reader.c7.RULE, "decision_partition": "validation", "base_model_refitted": False}
        (path / "diagnostics.json").write_text(json.dumps(diag))
        (path / "resolved_params.json").write_text(json.dumps(params))
        np.savez(path / "training.npz", fit_sample_ids=self.validation[0])
        np.savez(path / "predictions.npz", test_labels=self.validation[1])
        checksums = {f.name: sha256(f.read_bytes()).hexdigest() for f in path.iterdir()}
        fallback["checksums"] = {"predictions.npz": checksums["predictions.npz"]}
        row = {"run_id": "policy", "status": "success", "checksums": checksums}
        def replay():
            return reader._guard_record(root, 1000, 0, "Guard-LR[0]", "RW-LR", node, row, self.validation,
                                        sources, outputs, roots, failures)
        item, result = replay()
        self.assertIs(result, outputs["RW-LR"]["test"])
        self.assertEqual((item["system"], item["fallback"], item["selected_node_id"]), ("Guard-LR[0]", "RW-LR", "lr"))
        self.assertEqual(item["candidate_root_failure"], roots["candidate"])
        node["dependencies"] = ["ceo", "rf"]
        with self.assertRaisesRegex(ValueError, "source identities"):
            replay()
        node["dependencies"] = ["ceo", "lr"]
        diag["selected_run_id"] = "forest"
        payload = json.dumps(diag).encode()
        (path / "diagnostics.json").write_bytes(payload)
        checksums["diagnostics.json"] = sha256(payload).hexdigest()
        with self.assertRaisesRegex(ValueError, "validation-only replay"):
            replay()

    def test_paired_guards_must_share_candidate_and_selection_but_have_different_fallbacks(self):
        item = {"training_seed": 1000, "threshold": 0, "candidate_run_id": "raw", "candidate_node_id": "raw-node",
                "candidate_status": "success", "selected_role": "candidate", "validation_rows": 4,
                "validation_sample_ids_sha256": "ids", "gates": {"support": {"enabled": False}},
                "triggers": [], "fallback_run_id": "lr", "policy_run_id": "guard-lr"}
        other = {**item, "fallback_run_id": "rf", "policy_run_id": "guard-rf"}
        reader._verify_pair(item, other)
        for change in ({"candidate_run_id": "wrong"}, {"fallback_run_id": "lr"}, {"selected_role": "fallback"},
                       {"gates": {}}, {"validation_sample_ids_sha256": "wrong"}, {"policy_run_id": "guard-lr"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "one candidate"):
                reader._verify_pair(item, {**other, **change})

    def test_seed_insensitivity_requires_forced_gate_and_verified_logistic_path(self):
        ids, truth, groups, _ = self.validation
        runs = [PredictionRun(run_id=str(s), block_id=s, observation_ids=ids, y_true=truth, groups=groups,
                              decisions=truth, scores=truth.astype(float)) for s in reader.TRAINING_SEEDS]
        records = [{"training_seed": s, "selected_role": "fallback", "fallback_status": "success",
                    "selected_status": "success", "candidate_status": "success", "triggers": ["support"],
                    "gates": {"support": {"passed": False}}} for s in reader.TRAINING_SEEDS]
        fixed = reader.c7._policy_summary(50, records)
        evidence = reader.c4._stability("RW-LR", runs)
        stable = reader._stability(runs, fixed, evidence)
        self.assertTrue(stable["training_seed_insensitivity_verified"])
        events = reader._guard_events(fixed, records, {}, {}, stable)
        self.assertIsNone(events["deterioration"]["rate"])
        self.assertIsNone(events["selected_fallback_failure"]["wilson95"])
        self.assertIs(events["selected_fallback_failure"]["single_value"], False)
        for forced, source, observed in ((False, evidence, runs), (True, evidence, runs[:-1]),
                                         (True, reader.c4._stability("RW-RF", runs), runs)):
            policy = {**fixed, "structural_support_rejection": forced}
            self.assertFalse(reader._stability(observed, policy, source)["training_seed_insensitivity_verified"])

    def test_accepted_deterioration_uses_each_declared_fallback(self):
        rows = [{"training_seed": 1000, "selected_role": "candidate", "fallback_status": "success",
                 "candidate_status": "success", "selected_status": "success", "triggers": []}]
        policy = reader.c7._policy_summary(0, rows)
        evidence = {"training_seed_insensitivity_verified": False}
        observed = {1000: {"balanced_accuracy": .8, "equalized_odds_gap": .1}}
        better = deepcopy(observed)
        better[1000]["balanced_accuracy"] = .9
        lr = reader._guard_events(policy, rows, observed, observed, evidence)
        rf = reader._guard_events(policy, rows, observed, better, evidence)
        self.assertEqual((lr["deterioration"]["numerator"], rf["deterioration"]["numerator"]), (0, 1))
        self.assertEqual(rf["selected_fallback_failure"]["evaluable"], 0)

    def test_refuses_unregistered_comparisons_and_an_active_executor(self):
        with self.assertRaisesRegex(ValueError, "distinct selections"):
            list(reader.iter_s1_pairs(".", tags=["guard-0", "guard-0"]))
        with self.assertRaisesRegex(ValueError, "distinct selections"):
            list(reader.iter_s1_pairs(".", tags=["guard-off"]))
        with TemporaryDirectory() as tmp:
            (Path(tmp) / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "lease"):
                list(reader.iter_s1_pairs(tmp))
