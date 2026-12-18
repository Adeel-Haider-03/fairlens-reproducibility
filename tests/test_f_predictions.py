"""F assignment, neural recipe and validation-cost integrity checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import f_predictions as reader


def planned(dataset, seed):
    nodes, pairs = reader._plan(dataset, seed)
    for n in nodes.values():
        n["context"] = dict(dataset=dataset, training_seed=seed, encoding="onehot",
                            include_protected=True, repeat_id=0, threads=6)
    return nodes, pairs


class GridTests(unittest.TestCase):
    def test_2080_stages_two_controls_eight_settings_and_sixteen_children(self):
        self.assertEqual(reader.TRAINING_SEEDS, tuple(range(1000, 1010)))
        stages = set()
        for ds in reader.reader.DATASETS:
            for seed in reader.TRAINING_SEEDS:
                nodes, _ = planned(ds, seed)
                pairs, context, keys = reader._select(nodes, ds, seed)
                self.assertFalse(keys & stages)
                stages.update(keys)
                self.assertEqual(context["training_seed"], seed)
                self.assertEqual(len(pairs), 26)
                for e in (50, 150):
                    control = pairs[f"NN-{e}"][0]["spec"]
                    self.assertFalse(control["recipe"]["debias"])
                    self.assertEqual(control["recipe"]["num_epochs"], e)
                    for w in (.01, .1, .5, 1.):
                        name = f"ADB-{e}-{w}"
                        parent, prediction = pairs[name]
                        self.assertEqual(parent["spec"], {**control, "system": "ADB", "recipe": {
                            **control["recipe"], "debias": True, "adversary_loss_weight": w}})
                        self.assertEqual((control["dataset"], control["split_seed"], control["training_seed"]),
                                         (ds, 2000, seed))
                        for method in ("CEO", "TO"):
                            post, _ = pairs[f"{method}({name})"]
                            self.assertEqual(post["spec"]["fit_partition"], "validation")
                            self.assertEqual(post["spec"]["parent_fit_id"], parent["node_id"])
                            self.assertEqual(post["spec"]["parent_prediction_id"], prediction["node_id"])
                            self.assertEqual(post["dependencies"], [prediction["node_id"]])
                            self.assertEqual(post["spec"]["parent_score_transform"], "none")
                for fit, pred in pairs.values():
                    self.assertEqual(pred["spec"]["prediction_seed"], 3000)
                    self.assertEqual(pred["dependencies"], [fit["node_id"]])
        self.assertEqual(len(stages), 2080)

    def test_reject_wrong_epoch_parent_membership_seed_or_calibration(self):
        nodes, pairs = planned("compas", 1005)
        parent, prediction = pairs["ADB-150-1.0"]
        child = pairs["CEO(ADB-150-1.0)"][0]
        for node, field, value in (
                (parent, "spec", nodes[parent]["spec"] | {"recipe": reader.registry.recipe("ADB", 50, 1.)}),
                (parent, "experiments", ["C"]),
                (prediction, "spec", nodes[prediction]["spec"] | {"prediction_seed": 3010}),
                (child, "dependencies", [pairs["ADB-50-1.0"][1]]),
                (child, "spec", nodes[child]["spec"] | {"fit_partition": "test"}),
                (child, "spec", nodes[child]["spec"] | {"ceo_validity": "legacy_library_comparison"})):
            changed = deepcopy(nodes)
            changed[node][field] = value
            with self.subTest(node=node, field=field), self.assertRaisesRegex(ValueError, "incompatible F"):
                reader._select(changed, "compas", 1005)
        with self.assertRaisesRegex(ValueError, "missing F"):
            reader._select(nodes, "compas", 1006)
        for node in nodes.values():
            node["context"]["include_protected"] = False
        with self.assertRaisesRegex(ValueError, "inconsistent F context"):
            reader._select(nodes, "compas", 1005)

    def test_invalid_requests_and_executor_lease_are_rejected(self):
        with TemporaryDirectory() as folder:
            for selection in ([], ["taiwan", "taiwan"], ["unknown"]):
                with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "distinct"):
                    next(reader.iter_f_cells(folder, selection))
            (Path(folder) / ".executor-lease").touch()
            with self.assertRaisesRegex(ValueError, "executor lease"):
                next(reader.iter_f_cells(folder))


class NeuralTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"recipe": reader.registry.recipe("ADB", 150, .5), "training_seed": 1004, "system": "ADB"}
        self.params = {
            "adapter": {"num_epochs": 150, "training_seed": 1004, "adversary_loss_weight": .5, "debias": True,
                        "classifier_num_hidden_units": 200, "batch_size": 256, "decision_comparison": ">=",
                        "decision_threshold": .5, "threads": 6, "device": "CPU", "optimizer": "pinned AIF360 Adam",
                        "learning_rate": {"initial": .001, "decay_steps": 1000, "decay_rate": .96, "staircase": True}},
            "preprocessing": {"feature_names": ["numeric__x", "protected_attribute"], "encoding": "onehot",
                              "include_protected": True, "fit_partition": "train", "scale_numeric": True}}
        self.diag = {"actual_feature_names": ["numeric__x", "protected_attribute"], "actual_feature_count": 2,
                     "protected_metadata_count": 1, "instance_weights_consumed": False,
                     "weights_nonunit_supplied": False, "sampling": None, "batches_per_epoch": 2,
                     "rows_omitted_per_epoch": 88, "optimizer_steps": 300, "aif360_version": "0.6.1",
                     "tensorflow_version": "2.15.1", "implementation_sha256": reader.NEURAL_SOURCE,
                     "frozen_state": reader.decision_state("ADB", {}),
                     "score_semantics": dict.fromkeys(("validation", "test"), "outcome_probability")}

    def test_model_parameters_are_condition_specific(self):
        reader._verify_neural(self.spec, self.params, self.diag, 600)
        for key, value in (("num_epochs", 50), ("adversary_loss_weight", .1), ("training_seed", 1000),
                           ("debias", False), ("batch_size", 512), ("decision_comparison", ">")):
            changed = deepcopy(self.params)
            changed["adapter"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "model differs"):
                reader._verify_neural(self.spec, changed, self.diag, 600)

    def test_model_diagnostics_and_input_checks(self):
        for key, value in (("fit_partition", "test"), ("encoding", "ordinal"), ("include_protected", False),
                           ("feature_names", ["numeric__x"]), ("scale_numeric", False)):
            changed = deepcopy(self.params)
            changed["preprocessing"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "neural inputs"):
                reader._verify_neural(self.spec, changed, self.diag, 600)
        for key, value in (("actual_feature_count", 3), ("protected_metadata_count", 0), ("optimizer_steps", 100),
                           ("rows_omitted_per_epoch", 0), ("weights_nonunit_supplied", True),
                           ("implementation_sha256", "changed"), ("sampling", {"condition": "uniform"})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                reader._verify_neural(self.spec, self.params, self.diag | {key: value}, 600)


class WeightedCostTests(unittest.TestCase):
    validation = (np.arange(4), np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), np.arange(4))

    def test_valid_cost_and_reversed_group_assignment(self):
        scores = [.25, .75, .375, .625]
        for g in (0, 1):
            diag = {"base_rates": {"0": .5, "1": .5}, "mix_rates": {str(g): .5, str(1-g): 0.}}
            item = {}
            reader._verify_ceo(self.validation, scores, diag, False, item)
            self.assertEqual(item, {})
            with self.assertRaisesRegex(ValueError, "weighted validation cost"):
                reader._verify_ceo(self.validation, scores, diag, True, item)
            scores = scores[2:] + scores[:2]

    def test_invalid_mixing_rate_is_verified_and_retained_without_clamping(self):
        diag = {"base_rates": {"0": .5, "1": .5}, "mix_rates": {"0": 2., "1": 0.}}
        scores = [.25, .75, .75, .25]
        item = {}
        reader._verify_ceo(self.validation, scores, diag, True, item)
        self.assertEqual(item["failed_mix_rates"], {"0": 2., "1": 0.})
        self.assertEqual(item["failed_base_rates"], diag["base_rates"])
        for field, value in (("mix_rates", 1.), ("mix_rates", 2.1), ("base_rates", .4)):
            changed = deepcopy(diag)
            changed[field]["0"] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "weighted validation cost"):
                reader._verify_ceo(self.validation, scores, changed, True, {})
