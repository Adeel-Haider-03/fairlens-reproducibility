"""Audit separated RNG executions with synthetic arrays and recorded estimator calls."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from research.artifacts import canonical_hash
from scripts import legacy_rng_audit as audit
from scripts import legacy_separated_rng as adapter
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor


class SeparatedRNGAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior, data, spec, *_ = synthetic_favorable_predecessor()
        training = adapter.single.training.apply_training_preprocessing(prior, data.frame, spec)
        cls.previous = adapter.single.apply_single_protected(training)
        cls.prepared = adapter.apply_separated_rng(cls.previous)
        cls.success = cls.run_fixture()
        cls.failed = cls.run_fixture(fail_adb=True)

    @classmethod
    def run_fixture(cls, *, fail_adb=False):
        calls = []
        def predictions():
            return {p: (v.y.copy(), np.where(v.y, .8531, .1327)) for p, v in cls.prepared.parts.items() if p != "train"}

        def family(prepared, family, weights, seed, stage):
            calls.append(("family", seed))
            stage["predictor_fit_attempts"] += 1
            return predictions()

        def adversary(prepared, family, weights, stage):
            calls.append(("adb", prepared.metadata["legacy_seed"]))
            stage["predictor_fit_attempts"] += 1
            if fail_adb:
                raise RuntimeError("synthetic ADB failure")
            return predictions()

        def candidate(prepared, arrays, constraint, stage):
            calls.append((constraint, prepared.metadata["legacy_seed"]))
            stage["ceo_parameters"] = {"base_rates": {"0": .4, "1": .8}, "mix_rates": {"0": -.01, "1": .2}}
            return predictions()

        with (patch.object(adapter, "capture_provenance", return_value={}),
              patch.object(adapter, "_family_predictions", side_effect=family),
              patch.object(adapter.legacy, "_adversary", side_effect=adversary),
              patch.object(adapter.legacy, "_ceo", side_effect=candidate)):
            meta, arrays = adapter.run_separated_rng(cls.prepared, "TabNet")
        return meta, arrays, calls

    def verify(self, meta, arrays, previous=None):
        with patch.object(audit, "capture_provenance", return_value={}):
            return audit.verify_rng_outputs(meta, arrays, self.previous if previous is None else previous)

    def test_fits_and_candidate_calls_use_new_seeds_while_policy_and_outputs_replay(self):
        meta, arrays, calls = self.success
        metrics, masked = self.verify(meta, arrays)
        seed = 1000 + meta["legacy_seed"] - 42
        self.assertEqual(calls, [("family", seed), ("family", seed), ("adb", seed),
                                 ("fnr", 3000), ("fpr", 3000), ("weighted", 3000)])
        self.assertEqual(masked["status_counts"], {"success": 7})
        self.assertEqual(len(metrics), 6)
        self.assertEqual(masked["partition_id"], self.previous.metadata["partition_id"])
        ceo = meta["truthful_outputs"]["ceo_fnr"]
        self.assertEqual(ceo["calibration"]["score_parent_artifact_id"], meta["truthful_outputs"]["adb"]["source_artifact_id"])
        self.assertFalse(ceo["calibration"]["rates_in_unit_interval"])
        self.assertEqual(meta["truthful_outputs"]["historical_guard"]["predictions"], ceo["predictions"])
        self.assertEqual(metrics["ceo_fnr"]["test"]["overall"]["metrics"]["accuracy"]["value"], 1.)

    def test_legacy_training_or_prediction_seed_rejected_even_after_rehash(self):
        for name, field in (("baseline", "training_seed"), ("ceo_fnr", "prediction_seed"), ("adb", "training_seed")):
            with self.subTest(stage=name):
                meta, arrays, _ = deepcopy(self.success)
                s = meta["stages"][name]
                s["identity"][field] = 42
                s["run_id"] = canonical_hash(s["identity"])
                with self.assertRaisesRegex(ValueError, "identity differs|parent artifact differs"):
                    self.verify(meta, arrays)

    def test_failed_adb_blocks_all_raw_candidates_and_guard(self):
        meta, arrays, calls = self.failed
        metrics, masked = self.verify(meta, arrays)
        self.assertEqual(len(calls), 3)
        self.assertEqual(set(metrics), {"baseline", "reweighing"})
        self.assertEqual(masked["status_counts"], {"failed": 1, "success": 2, "blocked": 4})
        self.assertIsNone(meta["truthful_outputs"]["historical_guard"]["source_run_id"])
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.verify(meta, {**arrays, "ceo_weighted_test_scores": arrays["baseline_test_scores"]})

    def test_guard_uses_original_candidate_tie_order_and_signed_score_bytes(self):
        meta, arrays, _ = deepcopy(self.success)
        guard = meta["stages"]["historical_guard"]
        guard.update(selected_stage="ceo_weighted", selected_run_id=meta["stages"]["ceo_weighted"]["run_id"])
        with self.assertRaisesRegex(ValueError, "validation-only replay"):
            self.verify(meta, arrays)
        real = self.success[0]
        bad = {**arrays, "ceo_fnr_test_scores": arrays["ceo_fnr_test_scores"].copy()}
        bad["ceo_fnr_test_scores"][0] = .33
        with self.assertRaisesRegex(ValueError, "digest differs"):
            self.verify(real, bad)

    def test_modified_predecessor_matrix_saved_groups_or_weights_fail_closed(self):
        meta, arrays, _ = self.success
        prior = deepcopy(self.previous)
        prior.parts["train"].scaled[0, 0] += 1.
        with self.assertRaisesRegex(ValueError, "matrix differs"):
            self.verify(meta, arrays, prior)
        with self.assertRaisesRegex(ValueError, "vector changed"):
            self.verify(meta, {**arrays, "test_a": 1 - arrays["test_a"]})
        with self.assertRaisesRegex(ValueError, "weights differ"):
            self.verify(meta, {**arrays, "reweighing_weights": arrays["reweighing_weights"] + 1.})


if __name__ == "__main__":
    unittest.main()
