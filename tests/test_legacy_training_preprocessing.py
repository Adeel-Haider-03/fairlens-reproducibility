"""Track L train-only transformations and their routing, without real-data predictor fits."""
from dataclasses import replace
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import legacy_training_preprocessing as training
from scripts.legacy_accounting import ARCHIVE_NAME


def fixture():
    names = ["job", "age", "code", "race"]
    spec = {"dataset_id": "adult", "feature_columns": names[:-1], "numeric_features": ["age"],
            "categorical_features": ["job", "code"], "protected_source_columns": ["race"]}
    frame = pd.DataFrame({"job": ["a", "a", "b", None, "c", None, "z", None],
                          "age": [1, 3, 7, np.nan, 100, np.nan, 900, np.nan],
                          "code": [2, 2, 4, np.nan, 1, np.nan, 3, np.nan]})
    indices = {k: np.array(v) for k, v in {"train": [2, 0, 3, 1], "validation": [5, 4], "test": [6, 7]}.items()}
    parts = {}
    for name, ix in indices.items():
        # Sentinel matrices prove values from the previous transform are ignored.
        matrix = np.full((len(ix), len(names)), 99999.)
        parts[name] = training.legacy.Partition(ix, matrix, matrix, ix % 2, (ix % 2).astype(float))
    prep = {"rung": "favorable_labels", "dataset": "adult", "legacy_seed": 44, "feature_names": names,
            "partition_ordinals_sha256": {k: training._row_digest(ix) for k, ix in indices.items()},
            "protected_attribute": "race", "full_data_imputation": {"age": 99999.},
            "full_data_label_encoder_classes": {"job": ["a", "b", "c", "z"]}}
    raw_y = np.arange(len(frame)) % 2
    prep["data_sha256"] = "1" * 64
    prep["partition_id"] = training.partition_record(prep["data_sha256"], indices, raw_y, raw_y)["partition_id"]
    prep["adb_subprocess_sha256"] = hashlib.sha256(b"unused").hexdigest()
    obj = training.favorable.PreparedFavorable(parts, prep, b"unused", {p: r.y for p, r in parts.items()},
                                               {p: r.y.astype(str) for p, r in parts.items()})
    return obj, frame, spec


class TrainingPreprocessingTests(unittest.TestCase):
    def test_order_medians_category_modes_vocabulary_scaler_and_ordinal_unknown(self):
        old, frame, spec = fixture()
        prepared = training.apply_training_preprocessing(old, frame, spec)
        state = prepared.metadata["fit_state"]
        self.assertEqual(state["numeric_medians"], {"age": 3.})
        self.assertEqual(state["categorical_modes"], {"job": "a", "code": "2"})
        self.assertEqual(state["ordinal_categories"], {"job": ["a", "b"], "code": ["2", "4"]})
        expected = np.array([[1, 7, 1, 0], [0, 1, 0, 0], [0, 3, 0, 1], [0, 3, 0, 1]], dtype=float)
        np.testing.assert_array_equal(prepared.parts["train"].x, expected)
        np.testing.assert_allclose(prepared.parts["train"].scaled, (expected - expected.mean(0)) / expected.std(0))
        np.testing.assert_array_equal(prepared.parts["validation"].x, [[0, 3, 0, 1], [-1, 100, -1, 0]])
        self.assertEqual(prepared.metadata["partition_diagnostics"]["validation"],
                         {"missing_counts": {"age": 1, "job": 1, "code": 1},
                          "unknown_category_counts": {"job": 1, "code": 1}})
        self.assertNotIn("full_data_imputation", prepared.metadata)
        self.assertNotIn("full_data_label_encoder_classes", prepared.metadata)
        self.assertEqual(prepared.metadata["favorable_preparation_id"], training.canonical_hash(old.metadata))
        for name in prepared.parts:
            self.assertIs(prepared.parts[name].rows, old.parts[name].rows)
            self.assertIs(prepared.parts[name].y, old.parts[name].y)
            self.assertIs(prepared.parts[name].a, old.parts[name].a)
            self.assertTrue(np.all(old.parts[name].x == 99999.))
        json.dumps(prepared.metadata, allow_nan=False)

    def test_holdout_perturbations_cannot_change_train_state_or_matrix(self):
        old, frame, spec = fixture()
        reference = training.apply_training_preprocessing(old, frame, spec)
        changed = frame.copy()
        held = np.r_[old.parts["validation"].rows, old.parts["test"].rows]
        changed.loc[held, "job"] = "unseen everywhere in training"
        changed.loc[held, "age"] = 1.e12
        changed.loc[held, "code"] = 55.
        perturbed = training.apply_training_preprocessing(old, changed, spec)
        for key in ("fit_state", "fit_state_id"):
            self.assertEqual(perturbed.metadata[key], reference.metadata[key])
        self.assertEqual(perturbed.metadata["matrix_sha256"]["train"], reference.metadata["matrix_sha256"]["train"])
        for key in ("validation", "test"):
            self.assertNotEqual(perturbed.metadata["matrix_sha256"][key], reference.metadata["matrix_sha256"][key])
            np.testing.assert_array_equal(perturbed.parts[key].x[:, [0, 2]], -np.ones((2, 2)))

    def test_missing_training_values_cannot_be_rescued_by_holdout_values(self):
        old, frame, spec = fixture()
        for col, kind in (("job", "categorical"), ("age", "numeric")):
            changed = frame.copy()
            changed.loc[old.parts["train"].rows, col] = np.nan
            with self.assertRaisesRegex(ValueError, f"No training observations for {kind}"):
                training.apply_training_preprocessing(old, changed, spec)

    def test_source_and_split_order_mismatch_rejected(self):
        old, frame, spec = fixture()
        for bad in (frame.iloc[::-1], frame.rename(columns={"age": "unregistered"}), frame.iloc[:-1]):
            with self.assertRaises(ValueError):
                training.apply_training_preprocessing(old, bad, spec)
        corrupt = dict(old.parts)
        corrupt["train"] = replace(corrupt["train"], rows=corrupt["train"].rows[::-1])
        with self.assertRaisesRegex(ValueError, "Partition order"):
            training.apply_training_preprocessing(replace(old, parts=corrupt), frame, spec)

    def test_runtime_uses_rung_specific_source_preparation_and_effective_seeds(self):
        old, frame, spec = fixture()
        prepared = training.apply_training_preprocessing(old, frame, spec)
        def baseline(name, identity, stages, arrays, prepared, fn):
            stages[name] = {"identity": identity, "predictor_fit_attempts": 0}
        with (patch.object(training, "capture_provenance", return_value={}),
              patch.object(training.legacy, "_run_stage", side_effect=baseline),
              patch.object(training.legacy, "_run_mitigation") as mitigate):
            meta, arrays = training.run_training_preprocessing(prepared, "TabNet")
        self.assertEqual(meta["rung"], "training_only_preprocessing")
        self.assertEqual(meta["model_seed"], 42)
        self.assertEqual(meta["seed_roles"]["adb_training_seed"], 44)
        self.assertEqual(meta["seed_roles"]["prediction_seed"], 44)
        self.assertEqual(mitigate.call_args.args[4]["preparation_id"], training.canonical_hash(prepared.metadata))
        self.assertIs(arrays["train_source_label"], old.source_labels["train"])
        self.assertIs(arrays["test_legacy_y"], old.legacy_labels["test"])
        with self.assertRaisesRegex(ValueError, "training-only"):
            training.run_training_preprocessing(old, "RF")

    def test_mutation_after_preparation_is_rejected_before_any_fit(self):
        for key in ("x", "scaled", "y", "state", "adb_script"):
            with self.subTest(key=key):
                old, frame, spec = fixture()
                p = training.apply_training_preprocessing(old, frame, spec)
                if key == "state":
                    p.metadata["fit_state"]["numeric_medians"]["age"] = -10.
                elif key == "adb_script":
                    p.adb_script = b"modified worker"
                elif key == "y":
                    p.parts["test"].y[0] = 1 - p.parts["test"].y[0]
                else:
                    getattr(p.parts["validation"], key)[0, 0] += 1
                with patch.object(training.legacy, "_run_stage") as fit:
                    with self.assertRaises(ValueError):
                        training.run_training_preprocessing(p, "RF")
                    fit.assert_not_called()

    @unittest.skipUnless((training.ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME).is_file(), "Requires preserved inputs")
    def test_archive_wrapper_reproduces_retained_partition_and_unseen_adult_category(self):
        p = training.prepare_training_preprocessing(training.ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME, "adult", 45)
        diagnostics = p.metadata["partition_diagnostics"]
        self.assertEqual(diagnostics["validation"]["unknown_category_counts"]["native_country"], 1)
        self.assertEqual(diagnostics["train"]["unknown_category_counts"]["native_country"], 0)
        state = p.metadata["fit_state"]
        self.assertEqual(state["training_scaler"]["n_samples_seen"], 29304)
        self.assertNotIn("Holand-Netherlands", state["ordinal_categories"]["native_country"])
        self.assertEqual(p.metadata["fit_state_id"], training.canonical_hash(state))
