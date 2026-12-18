import math
import unittest

from scripts.estimate_campaign_resources import schedule, worker_cost


def stage(node_id, seed, parents=(), dataset="adult"):
    return {"kind": "prediction" if parents else "fit", "node_id": node_id, "dependencies": list(parents),
            "context": {"dataset": dataset, "split_manifest_id": dataset + "-split", "encoding": "onehot",
                        "include_protected": True, "training_seed": seed, "repeat_id": 0, "threads": 6}}


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self.pilot = {"cells": [
            {"counts": {"fit": 1, "prediction": 2}, "controller_elapsed_seconds": 30, "new_stage_elapsed_seconds": 20},
            {"counts": {"fit": 1}, "controller_elapsed_seconds": 60, "new_stage_elapsed_seconds": 30},
        ]}

    def test_batch_caps_aggregate_by_context_or_dataset(self):
        nodes = [stage(str(i), i // 4) for i in range(8)]
        nodes += [stage("taiwan", 0, dataset="taiwan"), {"kind": "legacy_task"}]
        result = worker_cost(nodes, self.pilot)
        self.assertEqual(result["controlled_nodes"], 9)
        self.assertEqual(result["contexts"], 3)
        self.assertEqual(result["scenario_launches"], 5)
        self.assertEqual(result["dataset_packed_launches"], 4)
        self.assertEqual(result["scenario_residual_seconds"], 100)
        self.assertEqual(result["dataset_packed_residual_seconds"], 80)

    def test_shared_parent_and_unresolved_dependency(self):
        root = stage("a", 0)
        child = stage("b", 0, ["a"])
        self.assertEqual(worker_cost([root, child, stage("c", 0, ["a"])], self.pilot)["scenario_launches"], 1)
        for nodes in ([root, root], [child, root], [root, stage("b", 1, ["a"])]):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                worker_cost(nodes, self.pilot)

    def test_stage_time_cannot_exceed_controller_time(self):
        self.pilot["cells"][0]["controller_elapsed_seconds"] = 19
        with self.assertRaises(ValueError):
            worker_cost([stage("a", 0)], self.pilot)

    def test_contingency_applies_once_and_full_cost_stays_unknown(self):
        result = schedule(20, 10, 2)
        self.assertEqual(result["subtotal_seconds"], 32)
        self.assertEqual(result["subtotal_with_contingency_seconds"], 48)
        self.assertIsNone(result["full_campaign_seconds"])
        for invalid in (math.inf, math.nan, -1):
            with self.assertRaises(ValueError):
                schedule(invalid, 10, 2)
