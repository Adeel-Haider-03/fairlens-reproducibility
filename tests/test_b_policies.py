"""Experiment B uses the same calibrated policy lineage in each split and preserves source failures."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from research import registry
from scripts import b_policies as policies, b_predictions as reader


class BPolicyTests(unittest.TestCase):
    def test_full_registry_minus_off_across_all_40_blocks(self):
        config = json.loads((reader.ROOT / "research/configs/experiments/paper.yaml").read_bytes())
        for dataset in registry.DATASETS:
            for seed in range(2000, 2010):
                expected = registry._Builder(config)
                expected.whole_cell(expected.cell(dataset, seed - 2000, 0), "B")
                original = {k: v for k, v in expected.nodes.items() if v["spec"].get("threshold") != "off"}
                nodes, pairs, main, (guards, candidates, adaptive) = reader._plan(dataset, seed, True)
                self.assertEqual(len(nodes), 71)
                self.assertEqual(nodes, original)
                for t, key in guards.items():
                    for node, fallback in ((key, "RW-LR"), (main[t], "RW-RF")):
                        self.assertEqual(nodes[node]["dependencies"], [pairs["CEO(ADB)"][1], pairs[fallback][1]])
                self.assertEqual(nodes[adaptive]["dependencies"],
                                 [candidates[k][1] for k in policies.s2.COSTS] + [pairs["RW-RF"][1]])
                self.assertNotEqual(candidates["weighted"], pairs["CEO(ADB)"])

    def test_reject_altered_legacy_parent_transform_gates_and_candidate_order(self):
        nodes, pairs, _, (guards, costs, adaptive) = reader._plan("compas", 2001, True)
        for node in nodes.values():
            node["context"] = nodes[pairs["ADB"][0]]["spec"]
        reader._select(nodes, "compas", 2001, True)
        for key, field, wrong in ((guards[25], "fallback_prediction_id", pairs["RW-RF"][1]),
                                  (costs["fnr"][0], "parent_score_transform", "none"),
                                  (costs["fpr"][0], "parent_prediction_id", pairs["NN"][1]),
                                  (costs["weighted"][0], "ceo_validity", "strict"),
                                  (adaptive, "support_min", 25), (adaptive, "tie_order", ["fpr", "fnr", "weighted"])):
            changed = deepcopy(nodes)
            changed[key]["spec"][field] = wrong
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "incompatible B"):
                reader._select(changed, "compas", 2001, True)

    def test_strict_failure_and_invalid_unselected_rates_survive_successful_policy(self):
        seed = 2003
        nodes, pairs, _, plan = reader._plan("german", seed, True)
        _, costs, adaptive = plan
        checksums = {f: "hash" for f in ("training.npz", "predictions.npz", "diagnostics.json", "resolved_params.json")}
        rows = {k: {"node_id": k, "run_id": f"run-{k}", "status": "success", "checksums": checksums}
                for k in nodes}
        parent = {"system": "ADB", "training_seed": 1000, "split_seed": seed,
                  "fit_node_id": pairs["ADB"][0], "prediction_node_id": pairs["ADB"][1],
                  "fit_run_id": "fit-adb", "prediction_run_id": "run-adb"}
        raw = {"prediction_status": "blocked", "root_failure": {"run_id": "failed-fit"},
               **{"parent_" + k: parent[k] for k in policies.c7.PARENT_IDS}}
        inputs = {"ADB": parent, "CEO(ADB)": raw}
        decisions = np.array([0, 1, 0, 1])
        ids = np.arange(4)
        population = dict.fromkeys(("validation", "test"), (ids, decisions, np.array([0, 0, 1, 1]), ids))
        fields = {"labels": decisions, "scores": decisions.astype(float)}
        outputs = {"ADB": {"test": fields}, "RW-RF": {"test": fields}}
        sources = {"RW-RF": rows[pairs["RW-RF"][1]]}
        for t in policies.c7.THRESHOLDS:
            inputs[f"Guard[{t}]"] = {"training_seed": 1000, "threshold": t, "candidate_run_id": "strict",
                                     "candidate_node_id": pairs["CEO(ADB)"][1], "candidate_status": "failed",
                                     "selected_role": "fallback", "validation_rows": None,
                                     "fallback_run_id": "forest", "policy_run_id": f"guard-{t}"}

        def guard(store, m, t, label, fallback, node, row, *args):
            return {**inputs[f"Guard[{t}]"], "system": label, "policy_run_id": row["run_id"],
                    "prediction_run_id": row["run_id"], "prediction_status": "completed",
                    "fallback_run_id": "logistic"}, fields

        def candidate(store, cost, fit, pred, parent_id, output, populations, item):
            self.assertEqual(parent_id, parent["prediction_run_id"])
            item.update(legacy_invalid_parameters=cost == "fnr", mix_rates={"0": 2 if cost == "fnr" else 0})
            return {"test": fields}

        choice = {"system": policies.s2.ADAPTIVE, "training_seed": 1000, "prediction_status": "completed",
                  "prediction_run_id": rows[adaptive]["run_id"], "selected_constraint": None}
        runs = {}
        with patch.object(policies.s1, "_guard_record", side_effect=guard), \
                patch.object(policies.s2, "_candidate", side_effect=candidate), \
                patch.object(policies.s2, "_policy_record", return_value=(choice, fields)):
            policies.read(Path("."), "german", seed, plan, nodes, rows, {}, {}, {}, population,
                          runs, inputs, outputs, sources)
        self.assertEqual(len(runs), 5)
        self.assertTrue(all(run.block_id == seed for run in runs.values()))
        self.assertTrue(all(inputs[name]["training_seed"] == 1000 for name in runs))
        self.assertEqual(inputs["CEO(ADB)"]["root_failure"]["run_id"], "failed-fit")
        recorded = inputs[policies.s2.ADAPTIVE]["candidates"]
        self.assertEqual(recorded.keys(), costs.keys())
        self.assertTrue(recorded["fnr"]["legacy_invalid_parameters"])
        self.assertEqual(recorded["fnr"]["mix_rates"]["0"], 2)
        self.assertEqual(recorded["weighted"]["prediction_node_id"], costs["weighted"][1])
        self.assertEqual(recorded["weighted"]["split_seed"], seed)

    def test_blocked_result_must_have_no_prediction_and_stays_in_accounting(self):
        receipt = {"system": "Guard-LR[50]", "prediction_status": "failed", "root_failure": {"run_id": "fit"}}
        inputs, runs = {}, {}
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            policies._append(2005, receipt, {}, None, runs, inputs)
        policies._append(2005, receipt, None, None, runs, inputs)
        self.assertFalse(runs)
        self.assertEqual(inputs["Guard-LR[50]"]["root_failure"]["run_id"], "fit")
        self.assertEqual(inputs["Guard-LR[50]"]["split_seed"], 2005)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            policies._append(2005, receipt, None, None, runs, inputs)
