"""Checks for the 40 split blocks, including active comparator paths and C1 weight evidence."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import b_predictions as reader
from scripts.reliability_a import TAGS
from scripts.reproduce import arm_labels


def planned(dataset, seed):
    nodes, pairs, guards, _ = reader._plan(dataset, seed, False)
    for node in nodes.values():
        node["context"] = dict(dataset=dataset, training_seed=1000, encoding="onehot",
                               include_protected=True, repeat_id=0, threads=6)
    return nodes, pairs, guards


class BlockTests(unittest.TestCase):
    def test_complete_disjoint_main_blocks(self):
        names = {name for c, tags in TAGS.items() for tag in tags for name in arm_labels(c, tag)[0]}
        stages = set()
        for dataset in reader.reader.DATASETS:
            for seed in reader.SPLIT_SEEDS:
                nodes, _, _ = planned(dataset, seed)
                pairs, guards, context, policy, selected = reader._select(nodes, dataset, seed, False)
                self.assertEqual(set(pairs) | {f"Guard[{t}]" for t in guards}, names)
                self.assertEqual(context["dataset"], dataset)
                self.assertIsNone(policy)
                self.assertFalse(stages & selected)
                stages.update(selected)
                for fit, pred in pairs.values():
                    if fit["kind"] == "fit":
                        self.assertEqual((fit["spec"]["dataset"], fit["spec"]["split_seed"], fit["spec"]["training_seed"]),
                                         (dataset, seed, 1000))
                    self.assertEqual(pred["spec"]["prediction_seed"], 3000)
                    self.assertEqual(pred["dependencies"], [fit["node_id"]])
                for guard in guards.values():
                    self.assertEqual(guard["dependencies"], [pairs[name][1]["node_id"] for name in ("CEO(ADB)", "RW-RF")])
        self.assertEqual(len(stages), 2400)

    def test_changed_identity_context_or_calibration_is_rejected(self):
        nodes, pairs, guards = planned("adult", 2008)
        for ds, seed in (("adult", 2007), ("compas", 2008)):
            with self.assertRaisesRegex(ValueError, "missing"):
                reader._select(nodes, ds, seed, False)
        for key, field, value in (
                (guards[0], "dependencies", [pairs["CEO(ADB)"][1], pairs["RW-LR"][1]]),
                (pairs["B-TabNet"][1], "experiments", ["A"]),
                (pairs["RW-RF"][0], "context", nodes[pairs["RW-RF"][0]]["context"] | {"training_seed": 1002}),
                (pairs["CEO(B-LR)"][0], "spec", nodes[pairs["CEO(B-LR)"][0]]["spec"] | {"fit_partition": "test"})):
            changed = deepcopy(nodes)
            changed[key][field] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "incompatible B"):
                reader._select(changed, "adult", 2008, False)

    def test_invalid_dataset_selections_and_active_executor_are_rejected(self):
        with TemporaryDirectory() as tmp:
            for selection in ([], ["adult", "adult"], ["unsupported"]):
                with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "distinct"):
                    next(reader.iter_b_blocks(tmp, selection))
            (Path(tmp) / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "executor lease"):
                next(reader.iter_b_blocks(tmp))


class DirectEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.train = np.arange(6), np.array([0, 0, 1, 0, 1, 1]), np.array([0, 0, 0, 1, 1, 1])
        self.weights = reader.classical._weight_summary(reader.classical.reweighing_weights(*self.train[1:]))
        self.rows, self.items = {}, {}
        for arm in reader.registry.PARENTS:
            self.items[arm] = {"fit_node_id": arm, "fit_status": "success"}
            diag = {"frozen_state": reader.decision_state(arm, {})}
            adapter = dict(threads=6, training_seed=1000)
            if arm.startswith(("B-", "RW-")):
                family, rw = arm.split("-")[1], arm.startswith("RW-")
                route = "estimator.fit(sample_weight)" if rw else "none"
                if family == "TabNet":
                    route = ("TabNet WeightedRandomSampler: replacement, N draws per epoch; not a weighted loss"
                             if rw else "uniform shuffled batches")
                diag.update(fit_rows=6, input_sample_weights=self.weights if rw else None, weight_routing=route,
                            validation_or_test_used_for_training=False)
                adapter.update(method="reweighing" if rw else "baseline", model_name=family,
                               estimator={"seed": 1000}, feature_names=["x"])
            else:
                diag.update(instance_weights_consumed=False, weights_nonunit_supplied=False)
                adapter.update(debias=arm != "NN")
            self.rows[arm] = {"diagnostics.json": diag, "resolved_params.json": {"adapter": adapter, "preprocessing": {}}}
        self.enterContext(patch.object(reader.c5, "_checked_json", side_effect=lambda store, row, key: row[key]))

    def test_weighted_and_control_paths_remain_distinct(self):
        reader._direct_evidence(None, self.train, self.items, self.rows)
        for family in reader.registry.FAMILIES:
            base, rw = [self.items[f"{arm}-{family}"] for arm in ("B", "RW")]
            self.assertIsNone(base["input_sample_weights"])
            self.assertEqual(rw["input_sample_weights"], self.weights)
            self.assertEqual(base["paired_settings_sha256"], rw["paired_settings_sha256"])
            self.assertNotEqual(base["weight_routing"], rw["weight_routing"])
        self.assertIn("WeightedRandomSampler", self.items["RW-TabNet"]["weight_routing"])

    def test_reject_inconsistent_preprocessing_weights_routing_and_neural_recipe(self):
        for arm, section, key, value in (
                ("RW-LightGBM", "diagnostics.json", "input_sample_weights", None),
                ("B-LR", "diagnostics.json", "input_sample_weights", self.weights),
                ("RW-TabNet", "diagnostics.json", "weight_routing", "estimator.fit(sample_weight)"),
                ("RW-XGBoost", "resolved_params.json", "preprocessing", {"different": True}),
                ("URS-ADB", "diagnostics.json", "instance_weights_consumed", True)):
            rows = deepcopy(self.rows)
            rows[arm][section][key] = value
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, "inconsistent"):
                reader._direct_evidence(None, self.train, self.items, rows)
        self.rows["RW-RF"]["resolved_params.json"]["adapter"]["estimator"]["seed"] = 1001
        with self.assertRaisesRegex(ValueError, "estimator"):
            reader._direct_evidence(None, self.train, self.items, self.rows)
