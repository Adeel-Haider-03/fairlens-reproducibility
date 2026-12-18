"""Independent checks on the T3 fit audit without fitting any estimators."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np

from scripts import t3_weights as audit


TRAIN = (np.array(list("daegbfhc")), np.array([0, 0, 0, 1, 0, 1, 1, 1]), np.array([0]*4 + [1]*4))


def _oracle():
    return {"internal_fit_count": 12, "internal_dummy_fit_count": 0, "oracle_execution_seconds": [1.]*12,
            "mixture_weights": {"0": 0., "1": .5, "2": .5, "3": 0.},
            "support_weight_audits": {str(i): audit.classical._weight_summary(np.asarray(v))
                                      for i, v in enumerate(([1., 1.], [1., 1.+1e-15], [.25, 1.75], [1.5, .5]))}}


class TrainingWeightTests(unittest.TestCase):
    def test_cell_factors_sorted_inverse_cdf_replacement_and_shared_uniforms(self):
        ids, y, g = TRAIN
        weights = audit._weights(y, g)
        np.testing.assert_equal(weights, [2/3]*3+[2., 2.]+[2/3]*3)
        with self.assertRaisesRegex(ValueError, "four training cells"):
            audit._weights(y[:4], g[:4])
        expected, report = audit._replay(TRAIN)
        order = np.argsort(ids)
        common = np.random.RandomState(5000).random_sample(len(y))
        for name, condition in audit.SAMPLING.items():
            result = report["sampling"][condition]
            mass = weights[order] if condition == "weighted" else np.ones(len(ids))
            positions = np.array([np.count_nonzero(np.cumsum(mass) <= u*mass.sum()) for u in common])
            saved, metadata = expected[name]
            self.assertEqual(metadata["common_uniforms"], common.tolist())
            np.testing.assert_equal(saved["draw_indices"], order[positions])
            np.testing.assert_equal(saved["fit_sample_ids"], ids[order[positions]])
            np.testing.assert_equal(saved["fit_instance_weights"], np.ones(len(ids)))
            self.assertEqual(result["distinct_rows"] + result["repeat_draws"], len(y))
            self.assertGreater(result["repeated_rows"], 0)
        self.assertLess(report["sampling"]["same_positions"], len(y))
        self.assertNotIn("draw_indices", expected["unit"][0])
        np.testing.assert_equal(expected["rw"][0]["fit_instance_weights"], weights)

    def test_replay_rejects_changes_to_sampler_draw_or_shared_uniforms(self):
        for key in ("replacement", "sampler_seed", "probabilities", "common_uniforms", "draw_indices"):
            bad = audit.c3._sampling_expectations(TRAIN)
            arrays, meta = bad["RRS-ADB"]
            if key == "draw_indices":
                arrays[key][0] += 1
            elif key == "replacement":
                meta[key] = False
            elif key == "sampler_seed":
                meta[key] += 1
            else:
                meta[key][0] = 1.
            with self.subTest(key=key), patch.object(audit.c3, "_sampling_expectations", return_value=bad):
                with self.assertRaisesRegex(ValueError, "independent sampling replay"):
                    audit._replay(TRAIN)

    def test_npz_identity_is_scoped_to_expected_route_and_hash_checked_each_time(self):
        expected, _ = audit._replay(TRAIN)
        stream = BytesIO()
        np.savez(stream, **expected["unit"][0])
        raw = stream.getvalue()
        fit = {"run_id": "example", "checksums": {"training.npz": sha256(raw).hexdigest()}}
        seen = set()
        with patch("pathlib.Path.read_bytes", return_value=raw) as read:
            for name in ("B-TabNet", "NN", "ADB", "EG-LR"):
                audit._training(audit.Path("."), fit, name, expected, seen)
            self.assertEqual(len(seen), 1)
            self.assertEqual(read.call_count, 4)
            for name in ("RW-TabNet", "RW-RF", "RRS-ADB"):
                with self.assertRaisesRegex(ValueError, "training rows or weights"):
                    audit._training(audit.Path("."), fit, name, expected, seen)
            read.return_value = raw+b"unexpected"
            with self.assertRaisesRegex(ValueError, "checksum"):
                audit._training(audit.Path("."), fit, "NN", expected, seen)

    def test_eg_counts_positive_mixture_mass_separately_from_retained_audits(self):
        data = _oracle()
        result = audit._oracle(data, 2)
        self.assertEqual((result["oracle_calls"], result["audited_predictors"], result["active_predictors"]),
                         (12, 4, 2))
        self.assertEqual((result["unequal_audits"], result["nonuniform_audits"], result["active_nonuniform_audits"]),
                         (3, 2, 1))
        for key, value in (("count", 1), ("max", -1), ("nonzero_count", 0), ("sum", 1.), ("sha256_float64", "0"*64)):
            bad = deepcopy(data)
            bad["support_weight_audits"]["0"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "EG"):
                audit._oracle(bad, 2)
        data["support_weight_audits"]["0"] = None
        with self.assertRaisesRegex(ValueError, "missing EG"):
            audit._oracle(data, 2)
        data["internal_dummy_fit_count"] = 1
        self.assertEqual(audit._oracle(data, 2)["audited_predictors"], 3)

    def test_classical_fit_path_rejects_misrouted_weights_or_validation_use(self):
        weights = audit.classical._weight_summary(audit._weights(*TRAIN[1:]))
        adapter = {"model_name": "LR", "training_seed": 1000, "threads": 6, "method": "reweighing",
                   "estimator": audit.classical._make_estimator("LR", 1000, 6, {}).get_params(deep=False)}
        diag = {"fit_rows": 8, "input_sample_weights": weights, "weight_routing": "estimator.fit(sample_weight)",
                "validation_or_test_used_for_training": False}
        summary = {"training_rows": 8, "weights": weights}
        audit._classical("RW-LR", 1000, adapter, diag, summary, None)
        for key, value in (("input_sample_weights", None), ("weight_routing", "none"),
                           ("validation_or_test_used_for_training", True)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "routing"):
                audit._classical("RW-LR", 1000, adapter, {**diag, key: value}, summary, None)

    def test_tabnet_requires_sampler_routing_and_full_epochs(self):
        settings = {"batch_size": 1024, "virtual_batch_size": 128, "max_epochs": 50, "compute_importance": True,
                    "drop_last": False, "eval_set": None, "num_workers": 0, "patience": 0, "pin_memory": False}
        estimator = {"seed": 1000, "device_name": "cpu", "n_a": 16, "n_d": 16, "n_steps": 3,
                     "optimizer_fn": "torch.optim.adam.Adam", "optimizer_params": {"lr": .02}}
        adapter = {"estimator": estimator, "fit": settings, "pytorch_tabnet_version": "4.1.0",
                   "torch_version": "2.10.0", "training_seed": 1000, "model_name": "TabNet",
                   "threads": 6, "method": "reweighing"}
        weights = audit.classical._weight_summary(audit._weights(*TRAIN[1:]))
        diag = {"early_stopping": False, "drop_last": False, "epochs_completed": 50, "loss_history": [1.]*50,
                "sampler_rng": "Torch CPU generator seeded with training_seed; model and sampler share declared stream",
                "fit_rows": 8, "validation_or_test_used_for_training": False, "input_sample_weights": weights,
                "weight_routing": "TabNet WeightedRandomSampler: replacement, N draws per epoch; not a weighted loss"}
        summary = {"training_rows": 8, "weights": weights}
        audit._classical("RW-TabNet", 1000, adapter, diag, summary, None)
        for key, value in (("weight_routing", "estimator.fit(sample_weight)"), ("epochs_completed", 49),
                           ("drop_last", True), ("sampler_rng", "unknown")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "T3"):
                audit._classical("RW-TabNet", 1000, adapter, {**diag, key: value}, summary, None)

    def test_neural_paths_share_seed_and_optimizer_but_only_control_disables_debiasing(self):
        adapter = {"training_seed": 1000, "threads": 6, "device": "CPU", "debias": True,
                   "optimizer": "pinned AIF360 Adam", "num_epochs": 50, "batch_size": 256,
                   "adversary_loss_weight": .1, "classifier_num_hidden_units": 200,
                   "decision_comparison": ">=", "decision_threshold": .5,
                   "learning_rate": {"initial": .001, "decay_steps": 1000, "decay_rate": .96, "staircase": True}}
        diag = {"instance_weights_consumed": False, "weights_nonunit_supplied": False,
                "implementation_sha256": audit.ADB_IMPLEMENTATION, "aif360_version": "0.6.1",
                "tensorflow_version": "2.15.1", "batches_per_epoch": 2,
                "rows_omitted_per_epoch": 88, "optimizer_steps": 100}
        control = audit._neural("NN", 1000, {**adapter, "debias": False}, diag, 600)
        for name in ("ADB", "URS-ADB", "RRS-ADB"):
            self.assertEqual(control, audit._neural(name, 1000, adapter, diag, 600))
        with self.assertRaisesRegex(ValueError, "T3"):
            audit._neural("NN", 1000, adapter, diag, 600)
        for key, value in (("implementation_sha256", "0"*64), ("weights_nonunit_supplied", True),
                           ("instance_weights_consumed", True), ("optimizer_steps", 101)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "T3"):
                audit._neural("RRS-ADB", 1000, adapter, {**diag, key: value}, 600)
