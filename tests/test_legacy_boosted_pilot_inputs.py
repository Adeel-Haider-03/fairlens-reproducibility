"""Regress both boosting recipes, their distinct task identities and prefit runtime checks."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import legacy_boosted_pilot_inputs as pilot
from scripts import legacy_separated_rng as rng
from tests.test_legacy_onehot_pilot_inputs import target_fixture
import numpy as np


class BoostedPilotInputTests(unittest.TestCase):
    def test_helper_applies_family_specific_parameters_and_weights_on_each_fit(self):
        x = np.array([[4., 1.], [1., 0.], [3., 0.], [2., 1.]])
        y = np.array([1, 0, 1, 0])
        prepared = SimpleNamespace(metadata={"target_column": "target", "protected_attribute": "group"},
                                   parts={p: SimpleNamespace(x=x, y=y, rows=np.arange(len(x))) for p in ("train", "test", "validation")},
                                   adb_script=b"fixture")
        weights = np.array([.7, 1.3, .6, 1.4])
        source = dict.fromkeys(pilot.SCIENTIFIC_HELPERS, "pinned")
        for family in pilot.FAMILIES:
            recipe = pilot._family_recipe(family, 1000, source)
            self.assertEqual(recipe["constructor_n_jobs"], "omitted")
            self.assertNotIn("n_jobs", recipe["constructor"])
            self.assertIsNone(recipe["baseline_weights"])
            self.assertEqual(recipe["reweighing_role"], "sample_weight")
            with self.subTest(family=family), patch(recipe["classifier"]) as constructor:
                model = constructor.return_value
                model.predict.return_value = y
                model.predict_proba.return_value = np.column_stack((1-y, y))
                for w in (None, weights):
                    stage = {"predictor_fit_attempts": 0}
                    rng._family_predictions(prepared, family, w, 1000, stage)
                    self.assertEqual(stage["predictor_fit_attempts"], 1)
                    constructor.assert_called_with(**recipe["constructor"])
                    actual_x, actual_y = model.fit.call_args.args
                    self.assertEqual(actual_x.dtype.name, recipe["input_dtype"])
                    np.testing.assert_array_equal(actual_x, x)
                    np.testing.assert_array_equal(actual_y, y)
                    if w is None:
                        self.assertEqual(model.fit.call_args.kwargs, {})
                    else:
                        self.assertEqual(set(model.fit.call_args.kwargs), {"sample_weight"})
                        np.testing.assert_array_equal(model.fit.call_args.kwargs["sample_weight"], weights)

    def test_only_the_two_registered_accounted_model_nodes_may_share_the_rf_inputs(self):
        old, rf_task, cell = target_fixture()
        nodes, tasks = [old], [rf_task]
        for family in pilot.FAMILIES:
            node = {**old, "node_id": f"node-{family}", "memberships": [f"adult:42:{family}:onehot"],
                    "spec": {**old["spec"], "family": family}}
            nodes.append(node)
            tasks.append({**rf_task, "node_id": node["node_id"], "family": family})
            cell["families"][family] = {"task_ids": {"onehot": node["node_id"]}, "seed_roles": cell["families"]["RF"]["seed_roles"]}
        for family in pilot.FAMILIES:
            self.assertEqual(pilot._target(nodes, tasks, cell, family, old["node_id"]), f"node-{family}")
        for family in ("RF", "TabNet", "xgboost"):
            with patch.object(pilot.rf, "inputs") as gates, self.assertRaisesRegex(ValueError, "Select XGBoost or LightGBM"):
                pilot.inputs(pilot.ARCHIVE, family, live=True)
            gates.assert_not_called()
        wrong = deepcopy(cell)
        wrong["families"]["XGBoost"]["task_ids"]["onehot"] = wrong["families"]["LightGBM"]["task_ids"]["onehot"]
        with self.assertRaisesRegex(ValueError, "distinct published"):
            pilot._target(nodes, tasks, wrong, "LightGBM", old["node_id"])
        with self.assertRaisesRegex(ValueError, "accounted"):
            pilot._target(nodes, [*tasks[:2], {**tasks[2], "family": "XGBoost"}], cell, "LightGBM", old["node_id"])

    def test_native_default_thread_configuration_without_training(self):
        sources = dict.fromkeys(pilot.SCIENTIFIC_HELPERS, "pinned")
        for family, native in (("XGBoost", {"xgboost_global_nthread": 0}), ("LightGBM", {"lightgbm_resolved_num_threads": 6})):
            recipe = pilot._family_recipe(family, 1000, sources)
            with self.subTest(family=family):
                self.assertEqual(pilot._thread_settings(family, recipe), {
                    "estimator_n_jobs": None, "omp_num_threads": 6, "loky_max_cpu_count": 6, **native})
                with patch.dict(pilot.os.environ, {"OMP_NUM_THREADS": "1"}), self.assertRaisesRegex(ValueError, "six-thread"):
                    pilot._thread_settings(family, recipe)

    def test_family_substitution_or_self_rehashed_recipe_fails_before_loading_data(self):
        evidence = pilot.rf._pinned(pilot.rf.EVIDENCE, pilot.rf.EVIDENCE_HASH)
        cell = evidence["datasets"]["adult"]["42"]
        common = {k: cell[k] for k in ("partition_id", "split_manifest_id", "split_seed", "split_file_sha256")}
        common.update(dataset="adult", legacy_seed=42, rung="onehot", seed_roles=pilot.rf.ROLES)
        for family in pilot.FAMILIES:
            recipe = pilot._family_recipe(family, 1000, evidence["source_files_sha256"])
            bad = {**recipe, "reweighing_role": "weighted_sampling"}
            binding = {**common, "family": family, "node_id": cell["families"][family]["task_ids"]["onehot"],
                       "family_recipe": bad, "family_recipe_id": pilot.canonical_hash(bad)}
            with self.subTest(family=family), patch("research.data.load_dataset") as load:
                with self.assertRaisesRegex(ValueError, "classifier recipe"):
                    pilot.prepare(pilot.ARCHIVE, binding)
                with self.assertRaisesRegex(ValueError, "registered Adult"):
                    pilot.prepare(pilot.ARCHIVE, {**binding, "node_id": cell["families"]["RF"]["task_ids"]["onehot"]})
                load.assert_not_called()
