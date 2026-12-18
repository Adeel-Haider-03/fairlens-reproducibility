"""Verify the TabNet pilot's registry scope, versioned fit recipe and shared one-hot matrix identity."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import legacy_tabnet_pilot_inputs as tabnet
import numpy as np

from scripts import legacy_separated_rng as rng
from scripts.legacy_onehot_pilot_inputs import OPERATIONS
from tests.test_legacy_onehot_pilot_inputs import target_fixture


class TabNetPilotInputsTests(unittest.TestCase):
    def test_matched_rf_and_registered_tabnet_must_remain_distinct(self):
        reference, _, cell = target_fixture()
        node = {**reference, "node_id": "tabnet", "spec": {**reference["spec"], "family": "TabNet"},
                "memberships": ["adult:42:TabNet:onehot"]}
        cell["families"]["TabNet"] = {"task_ids": {"onehot": "tabnet"}, "seed_roles": dict(tabnet.rf.ROLES)}
        task = {"node_id": "tabnet", "dataset": "adult", "family": "TabNet", "legacy_seed": 42, "kind": "legacy_task",
                "operations": OPERATIONS["legacy_task"], "rungs": ["onehot"]}
        self.assertEqual(tabnet._target([reference, node], [task], cell, reference["node_id"]), "tabnet")
        other_seed = deepcopy(cell)
        other_seed["families"]["TabNet"]["seed_roles"]["training_seed"] = 42
        for nodes, tasks, bound in (
            ([reference], [task], cell),
            ([reference, node, node], [task], cell),
            ([reference, {**node, "node_id": reference["node_id"]}], [task], cell),
            ([reference, {**node, "spec": {**node["spec"], "family": "RF"}}], [task], cell),
            ([reference, node], [{**task, "operations": {**task["operations"], "reweighted": 0}}], cell),
            ([reference, node], [task], other_seed),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                tabnet._target(nodes, tasks, bound, reference["node_id"])

    def test_declared_tabnet_recipe_matches_baseline_and_weighted_helper_calls(self):
        from torch.optim import Adam
        recipe = tabnet._family_recipe(1000, "source")
        x = np.array([[1., 0.], [2., 1.], [1., 1.], [2., 0.]])
        y = np.array([0, 1, 0, 1])
        prepared = SimpleNamespace(parts={p: SimpleNamespace(x=x, y=y, rows=np.arange(len(x))) for p in ("train", "test", "validation")})
        args = recipe["constructor"]
        weights = np.array([2., 1., 3., 1.])
        with patch("pytorch_tabnet.tab_model.TabNetClassifier") as constructor:
            model = constructor.return_value
            model.predict.return_value = y
            model.predict_proba.return_value = np.column_stack((1-y, y))
            for w in (None, weights):
                attempts = {"predictor_fit_attempts": 0}
                rng._family_predictions(prepared, "TabNet", w, 1000, attempts)
                self.assertEqual(attempts["predictor_fit_attempts"], 1)
                self.assertEqual(args["optimizer_fn"], "torch.optim.Adam")
                constructor.assert_called_with(**{**args, "optimizer_fn": Adam})
                fit_x, fit_y = model.fit.call_args.args
                self.assertEqual(fit_x.dtype.name, recipe["input_dtype"])
                np.testing.assert_array_equal(fit_y, y)
                actual = dict(model.fit.call_args.kwargs)
                observed_weights = actual.pop("weights")
                self.assertEqual(actual, recipe["fit"])
                if w is None:
                    self.assertEqual(observed_weights, recipe["baseline_weights"])
                else:
                    self.assertEqual(recipe["reweighing_role"], "weighted_sampling")
                    np.testing.assert_array_equal(observed_weights, weights)
        self.assertEqual(recipe["libraries"], {"pytorch-tabnet": "4.1.0", "torch": "2.10.0"})

    def test_substituted_family_or_sampling_recipe_cannot_load_training_data(self):
        evidence = tabnet.rf._pinned(tabnet.rf.EVIDENCE, tabnet.rf.EVIDENCE_HASH)
        cell = evidence["datasets"]["adult"]["42"]
        binding = {k: cell[k] for k in ("partition_id", "split_manifest_id", "split_seed", "split_file_sha256")}
        binding.update(dataset="adult", family="TabNet", legacy_seed=42, rung="onehot", seed_roles=dict(tabnet.rf.ROLES),
                       node_id=cell["families"]["TabNet"]["task_ids"]["onehot"])
        recipe = tabnet._family_recipe(1000, evidence["source_files_sha256"][tabnet.FAMILY_SOURCE])
        wrong = {**recipe, "reweighing_role": "sample_weight"}
        with patch("research.data.load_dataset") as load:
            with self.assertRaisesRegex(ValueError, "final Adult TabNet"):
                tabnet.prepare(tabnet.ARCHIVE, {**binding, "family": "RF"})
            with self.assertRaisesRegex(ValueError, "sampling recipe"):
                tabnet.prepare(tabnet.ARCHIVE, {**binding, "family_recipe": wrong, "family_recipe_id": tabnet.canonical_hash(wrong)})
            load.assert_not_called()
