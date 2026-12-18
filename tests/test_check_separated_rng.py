"""Regression checks for distinguishing seed changes from changes to the data."""
from copy import deepcopy
import unittest

from scripts import check_separated_rng as check
from scripts.check_single_protected import check_boundary
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor


class SeedEvidenceTests(unittest.TestCase):
    def test_rejects_historical_tabnet_training_seed_and_changed_split_or_ceo_seed(self):
        seed = 45
        roles = {"split_seed": seed, "training_seed": 1003, "adb_training_seed": 1003, "prediction_seed": 3000}
        protocol = {"historical": {"split": seed, "tree_training": seed, "tabnet_training": 42,
                                   "adb_training": seed, "ceo_prediction": seed},
                    check.RUNG: {"split": seed, "tree_training": 1003, "tabnet_training": 1003,
                                 "adb_training": 1003, "ceo_prediction": 3000}}
        for family in check.LEGACY_FAMILIES:
            result = check.verify_roles("german", family, seed, roles, protocol)
            self.assertEqual(result["before"]["training_seed"], 42 if family == "TabNet" else seed)
            self.assertEqual(result["after"], roles)
        for key, wrong in (("split_seed", 2003), ("training_seed", 42), ("adb_training_seed", seed),
                           ("prediction_seed", 1003)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Prepared seed roles"):
                check.verify_roles("german", "TabNet", seed, {**roles, key: wrong}, protocol)
        protocol[check.RUNG]["tree_training"] = seed
        with self.assertRaisesRegex(ValueError, "reviewed protocol"):
            check.verify_roles("german", "RF", seed, roles, protocol)

    def test_reports_all_partitions_and_detects_changed_order_matrix_or_split_binding(self):
        from scripts.legacy_separated_rng import apply_separated_rng

        favorable, data, spec, protocol, *_ = synthetic_favorable_predecessor()
        training = check.single.training.apply_training_preprocessing(favorable, data.frame, spec)
        parent = check.single.apply_single_protected(training)
        prep = apply_separated_rng(parent)
        prior = {k: parent.metadata[k] for k in ("partition_id", "fit_state_id", "adb_boundary_id", "adb_feature_names")}
        prior["source_features"] = parent.metadata["feature_names"]
        prior["partitions"] = check_boundary(parent.metadata, training)
        bindings = protocol["bindings"]["compas/42"]
        for rung in (check.single.RUNG, check.RUNG):
            bindings[rung] = dict(bindings["training_only_preprocessing"])
        proof = check.check_inputs(parent, prep, prior, protocol)
        self.assertEqual(set(proof), set(check.PARTITIONS))
        for key in ("ordinals_sha256", "ordinary_predictors_sha256", "estimator_sha256"):
            wrong = deepcopy(prior)
            wrong["partitions"]["validation"][key] = "0" * 64
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "validation"):
                check.check_inputs(parent, prep, wrong, protocol)
        bindings[check.RUNG]["split_seed"] = 2000
        with self.assertRaisesRegex(ValueError, "new split"):
            check.check_inputs(parent, prep, prior, protocol)
