"""Exercise raw prediction references, guard choices and estimator substitutions."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from scripts import legacy_single_protected as single
from scripts import legacy_truthful_outputs as truth
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor


class TruthfulOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior, data, spec, *_ = synthetic_favorable_predecessor()
        parent = single.training.apply_training_preprocessing(prior, data.frame, spec)
        cls.prepared = single.apply_single_protected(parent)

    def run_fixture(self, *, fail_adb=False, majority=False, fail_fnr=False, family="RF"):
        partitions = self.prepared.parts

        def predictions(constant=False):
            result = {}
            for p in ("validation", "test"):
                y = partitions[p].y
                labels = np.zeros_like(y) if constant else y.copy()
                result[p] = (labels, np.where(labels, .8, .2))
            return result

        def predictor(*args):
            args[-1]["predictor_fit_attempts"] += 1
            return predictions()

        def adversary(*args):
            if fail_adb:
                args[-1]["predictor_fit_attempts"] += 1
                raise RuntimeError("fixture worker failure")
            return predictor(*args)

        def ceo(prepared, arrays, constraint, stage):
            if constraint == "fnr" and fail_fnr:
                raise ValueError("fixture calibration failure")
            stage["ceo_parameters"] = {"base_rates": {"0": .4, "1": .6},
                                       "mix_rates": {"0": -.1 if constraint == "weighted" else .1, "1": .6}}
            return predictions(constant=majority)

        # Exercise the real tagged sklearn ValueError recovery on this path.
        model_patch = (patch("sklearn.ensemble.RandomForestClassifier.fit", side_effect=ValueError("fixture fit failure"))
                       if majority else patch.object(single.legacy, "_baseline", side_effect=predictor))
        with (model_patch, patch.object(single.legacy, "_adversary", side_effect=adversary),
              patch.object(single.legacy, "_ceo", side_effect=ceo)):
            return single.run_single_protected(self.prepared, family)

    def test_tied_candidates_use_first_qualified_source_and_authenticate_heldout_arrays(self):
        meta, arrays = self.run_fixture()
        outputs = meta["truthful_outputs"]
        self.assertEqual(truth.verify_truthful_outputs(meta, arrays)["raw_prediction_stages"], 6)
        self.assertEqual(outputs["adb"]["realized_method"], "ADB")
        self.assertIsNone(outputs["adb"]["classifier"]["base_model_parent_run_id"])
        self.assertFalse(outputs["adb"]["classifier"]["classification_loss_uses_instance_weights"])
        self.assertEqual(outputs["baseline"]["realized_method"], "RF")
        self.assertEqual(outputs["reweighing"]["realized_method"], "RW-RF")
        for cost in ("fnr", "fpr", "weighted"):
            row = outputs["ceo_" + cost]
            self.assertEqual(row["realized_method"], "ADB+CEO-" + cost)
            self.assertEqual(row["calibration"]["score_parent_artifact_id"], outputs["adb"]["source_artifact_id"])
            self.assertEqual(row["calibration"]["rates_in_unit_interval"], cost != "weighted")
        self.assertEqual(outputs["ceo_weighted"]["calibration"]["raw_parameters"]["mix_rates"]["0"], -.1)
        guard = outputs["historical_guard"]
        self.assertEqual(guard["source_stage"], "ceo_fnr")
        self.assertEqual(guard["source_artifact_id"], outputs["ceo_fnr"]["source_artifact_id"])
        self.assertEqual(guard["predictions"], outputs["ceo_fnr"]["predictions"])
        bad = deepcopy(meta)
        bad["truthful_outputs"]["historical_guard"]["source_run_id"] = outputs["ceo_fpr"]["run_id"]
        with self.assertRaisesRegex(ValueError, "lineage differs"):
            truth.verify_truthful_outputs(bad, arrays)
        scores = arrays["ceo_fnr_test_scores"].copy()
        scores[0] = .51
        with self.assertRaisesRegex(ValueError, "digest differs"):
            truth.verify_truthful_outputs(meta, {**arrays, "ceo_fnr_test_scores": scores})

    def test_guard_resolves_reweighed_estimator_failure_to_actual_majority_decisions(self):
        meta, arrays = self.run_fixture(majority=True)
        outputs = meta["truthful_outputs"]
        for name in ("baseline", "reweighing"):
            self.assertEqual(outputs[name]["majority_fallback"]["exception"], "ValueError")
            self.assertEqual(outputs[name]["realized_method"], "training_majority")
            self.assertEqual(outputs[name]["predictor_fit_attempts"], 1)
        guard = outputs["historical_guard"]
        self.assertEqual(guard["source_stage"], "reweighing")
        self.assertEqual(guard["realized_method"], "training_majority")
        self.assertEqual(guard["selection"]["triggers"], ["no_qualified_candidate"])
        for p in ("validation", "test"):
            source = guard["predictions"][p]
            self.assertTrue(np.all(arrays[source["scores"]["array"]] == .5))
            self.assertTrue(np.all(arrays[source["labels"]["array"]] == np.bincount(arrays["train_y"]).argmax()))

    def test_single_class_substitution_requires_zero_fits_and_cannot_claim_nominal_success(self):
        arrays = {"train_y": np.array([1, 1])}
        for p in ("validation", "test"):
            arrays[f"baseline_{p}_labels"] = np.array([1])
            arrays[f"baseline_{p}_scores"] = np.array([.5])
        stage = {"predictor_fit_attempts": 0, "majority_fallback": {"reason": "single training class"}}
        self.assertEqual(truth._family_method("baseline", "RF", stage, arrays)[0], "training_majority")
        with self.assertRaises(ValueError):
            truth._family_method("baseline", "RF", {"predictor_fit_attempts": 1}, arrays)
        arrays["baseline_test_scores"][0] = .8
        with self.assertRaisesRegex(ValueError, "predictions differ"):
            truth._family_method("baseline", "RF", stage, arrays)

    def test_adb_failure_blocks_derived_stages_without_claiming_any_predictions(self):
        meta, arrays = self.run_fixture(fail_adb=True)
        outputs = meta["truthful_outputs"]
        self.assertEqual(outputs["adb"]["error"]["type"], "RuntimeError")
        for name in ("adb", *truth.CANDIDATES, "historical_guard"):
            self.assertEqual(outputs[name]["status"], "failed" if name == "adb" else "blocked")
            self.assertEqual(outputs[name]["predictions"], {})
            self.assertIsNone(outputs[name]["realized_method"])
            self.assertIsNone(outputs[name]["source_run_id"])
        self.assertIsNone(outputs["historical_guard"]["selection"]["selected_stage"])
        extra = {**arrays, "adb_test_labels": arrays["baseline_test_labels"]}
        with self.assertRaisesRegex(ValueError, "Unexpected prediction arrays"):
            truth.verify_truthful_outputs(meta, extra)

    def test_failed_candidate_retains_its_error_and_next_valid_candidate_is_selected(self):
        meta, arrays = self.run_fixture(fail_fnr=True, family="TabNet")
        outputs = meta["truthful_outputs"]
        self.assertEqual(outputs["ceo_fnr"]["error"]["type"], "ValueError")
        self.assertIsNone(outputs["ceo_fnr"]["source_stage"])
        self.assertEqual(outputs["historical_guard"]["source_stage"], "ceo_fpr")
        self.assertEqual(outputs["reweighing"]["requested_training_weights"]["role"], "weighted_sampling")
        self.assertEqual(truth.verify_truthful_outputs(meta, arrays)["stages_verified"], 7)
