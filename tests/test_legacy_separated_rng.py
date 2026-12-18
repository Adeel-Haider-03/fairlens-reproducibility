"""Record the actual family constructor, archived ADB payload and CEO constructor seeds on synthetic rows."""
from dataclasses import replace
from pathlib import Path
import pickle
import unittest
from unittest.mock import MagicMock, patch
import warnings

import numpy as np

from scripts import legacy_separated_rng as rng
from tests.test_legacy_single_protected import predecessor


CONSTRUCTORS = {"RF": "sklearn.ensemble.RandomForestClassifier", "XGBoost": "xgboost.XGBClassifier",
                "LightGBM": "lightgbm.LGBMClassifier", "TabNet": "pytorch_tabnet.tab_model.TabNetClassifier"}


def prepared_at(seed):
    source = predecessor()
    source = replace(source, metadata={**source.metadata, "legacy_seed": seed})
    return rng.single.apply_single_protected(source)


class SeparatedRngTests(unittest.TestCase):
    def test_all_five_seed_roles_preserve_the_predecessor_arrays(self):
        for seed in (42, 43, 44, 45, 46):
            with self.subTest(seed=seed):
                old = prepared_at(seed)
                p = rng.apply_separated_rng(old)
                self.assertEqual(p.metadata["rng_seeds"], {"split_seed": seed, "training_seed": 1000 + seed - 42,
                                 "adb_training_seed": 1000 + seed - 42, "prediction_seed": 3000})
                self.assertEqual(p.metadata["single_preparation_id"], old.prepared_id)
                self.assertEqual(p.prepared_id, rng.canonical_hash(p.metadata))
                self.assertNotEqual(p.prepared_id, old.prepared_id)
                self.assertIs(p.parts, old.parts)
                self.assertEqual(p.metadata["partition_id"], old.metadata["partition_id"])

    def test_real_constructor_arguments_and_serialized_worker_payload_match_independent_seeds(self):
        from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing

        old = prepared_at(45)
        p = rng.apply_separated_rng(old)
        for family, constructor_path in CONSTRUCTORS.items():
            with self.subTest(family=family):
                fake = MagicMock()
                fake.predict.side_effect = lambda x: (x[:, -1] > .5).astype(int)
                fake.predict_proba.side_effect = lambda x: np.column_stack((.8 - .6*x[:, -1], .2 + .6*x[:, -1]))
                payloads = []
                def child(argv, **kwargs):
                    with Path(argv[2]).open("rb") as stream:
                        payload = pickle.load(stream)
                    payloads.append(payload)
                    self.assertEqual(Path(argv[1]).read_bytes(), old.adb_script)
                    with Path(argv[3]).open("wb") as stream:
                        pickle.dump([{"labels": groups.astype(int), "scores": .2 + .6*groups}
                                     for groups in payload["predict_prots"]], stream)
                    process = MagicMock()
                    process.__enter__.return_value = process
                    process.pid = 777
                    process.returncode = 0
                    process.poll.return_value = 0
                    return process
                with (patch(constructor_path, return_value=fake) as constructor,
                      patch("aif360.algorithms.postprocessing.CalibratedEqOddsPostprocessing",
                            wraps=CalibratedEqOddsPostprocessing) as ceo,
                      patch.object(rng, "capture_provenance", return_value={}),
                      patch.object(rng.legacy.subprocess, "Popen", side_effect=child),
                      warnings.catch_warnings()):
                    # The small fixture deliberately omits two group/outcome combinations.
                    warnings.simplefilter("ignore", RuntimeWarning)
                    meta, arrays = rng.run_separated_rng(p, family)
                self.assertEqual(meta["legacy_seed"], 45)
                self.assertEqual(meta["model_seed"], 1003)
                self.assertEqual(meta["predictor_fit_attempts"], 3)
                self.assertEqual(len(constructor.call_args_list), 2)
                seed_key = "seed" if family == "TabNet" else "random_state"
                self.assertEqual([call.kwargs[seed_key] for call in constructor.call_args_list], [1003, 1003])
                self.assertEqual(fake.fit.call_count, 2)
                first, rw = fake.fit.call_args_list
                if family == "TabNet":
                    self.assertEqual(first.kwargs["weights"], 0)
                    self.assertEqual(first.args[0].dtype, np.float32)
                else:
                    self.assertNotIn("sample_weight", first.kwargs)
                np.testing.assert_array_equal(rw.kwargs["weights" if family == "TabNet" else "sample_weight"],
                                              arrays["reweighing_weights"])
                payload, = payloads
                self.assertEqual(payload["seed"], 1003)
                np.testing.assert_array_equal(payload["X_train"], old.parts["train"].scaled[:, :-1])
                np.testing.assert_array_equal(payload["instance_weights"], arrays["reweighing_weights"])
                self.assertEqual([c.kwargs["seed"] for c in ceo.call_args_list], [3000, 3000, 3000])
                self.assertEqual([c.kwargs["cost_constraint"] for c in ceo.call_args_list], list(rng.legacy.CONSTRAINTS))
                self.assertEqual(meta["stages"]["historical_guard"]["selected_stage"], "reweighing")
                self.assertEqual(meta["truthful_outputs"]["baseline"]["realized_method"], family)
                self.assertEqual(meta["truthful_outputs"]["reweighing"]["realized_method"], "RW-" + family)
                self.assertEqual(p.prepared_id, rng.canonical_hash(p.metadata))

    def test_modified_seed_or_upstream_identity_cannot_start_a_fit(self):
        old = prepared_at(44)
        for field in ("legacy_seed", "single_preparation_id", "rng_seeds"):
            p = rng.apply_separated_rng(old)
            if field == "rng_seeds":
                p.metadata[field]["prediction_seed"] = 44
            else:
                p.metadata[field] = 46 if field == "legacy_seed" else "0" * 64
            with patch.object(rng.legacy, "_run_stage") as fit:
                with self.assertRaisesRegex(ValueError, "original identity"):
                    rng.run_separated_rng(p, "TabNet")
                fit.assert_not_called()
        old.metadata["legacy_seed"] = 42
        with self.assertRaisesRegex(ValueError, "original identity"):
            rng.apply_separated_rng(old)
