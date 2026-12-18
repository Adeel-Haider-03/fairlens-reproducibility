"""Historical adapter fixtures, including no-fit reconstruction of archived Adult rows."""
import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from scripts import legacy_compatibility as legacy
from scripts.legacy_accounting import ARCHIVE_NAME


def fixture(n=1500):
    rows = ["age,job,race,income"]
    for i in range(n):
        job = "?" if i % 31 == 0 else "basic" if i % 3 else "other"
        group = "White" if i % 2 else "Other"
        target = ">50K" if i % 5 == 0 else "<=50K"
        rows.append(f"{i},{job},{group},{target}")
    config = {"feature_columns": ["age", "job"], "target_column": "income", "protected_attribute": "race",
              "favorable_value": None, "privileged_value": "White"}
    data = ("\n".join(rows) + "\n").encode()
    parts, meta = legacy._prepare_csv(data, config, "adult", 42)
    meta["adb_subprocess_sha256"] = hashlib.sha256(b"mock").hexdigest()
    return legacy.Prepared(parts, meta, b"mock")


def fake_predictions(prepared):
    out = {}
    for name in ("test", "validation"):
        # Numeric predictor in fixture equals stable row ordinal.
        labels = (prepared.parts[name].x[:, 0].astype(int) % 5 == 0).astype(int)
        out[name] = (labels, np.where(labels, .8, .2))
    return out


def fake_base(prepared, family, indices, weights, stage):
    stage["predictor_fit_attempts"] += 1
    return fake_predictions(prepared)


def fake_adb(prepared, family, weights, stage):
    stage["predictor_fit_attempts"] += 1
    return fake_predictions(prepared)


class LegacyCompatibilityTests(unittest.TestCase):
    def test_preprocessing_uses_full_data_modes_and_sorted_encoding_but_training_scaler(self):
        p = fixture()
        self.assertEqual(p.metadata["full_data_imputation"], {"job": "basic"})
        self.assertEqual(p.metadata["full_data_label_encoder_classes"], {"job": ["basic", "other"]})
        self.assertEqual(p.metadata["feature_names"], ["age", "job", "race"])
        self.assertEqual(p.metadata["adb_feature_names"], ["x0", "x1", "x2", "race"])
        for v in p.parts.values():
            np.testing.assert_array_equal(v.rows, v.x[:, 0])
            np.testing.assert_array_equal(v.a, v.x[:, -1])
            np.testing.assert_array_equal(v.y, v.rows % 5 == 0)
        np.testing.assert_allclose(p.parts["train"].scaled.mean(axis=0), 0, atol=1e-13)
        self.assertFalse(np.allclose(p.parts["validation"].scaled.mean(axis=0), 0))

    @unittest.skipUnless((legacy.ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME).is_file(), "Requires archive")
    def test_verified_archive_reconstructs_adult_seed42_without_fitting(self):
        archive = legacy.ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME
        p = legacy.prepare_historical(archive, "adult", 42)
        self.assertEqual(p.metadata["matrix_shapes"]["train"], [29304, 14])
        self.assertEqual(np.bincount(p.parts["train"].y).tolist(), [22292, 7012])
        self.assertEqual(len(p.metadata["adb_feature_names"]), 15)
        self.assertEqual(p.metadata["adb_subprocess_sha256"], hashlib.sha256(p.adb_script).hexdigest())
        # Isolate only these two exact methods from the already digest-verified
        # tag. The full module imports unrelated image-free dashboard dependencies
        # and enables TF1 graph mode even for data preparation.
        with ZipFile(archive) as saved:
            with ZipFile(io.BytesIO(saved.read("metadata/fyp-tag.zip"))) as tag:
                source = tag.read("backend/fairness_engine.py")
            csv = saved.read("working-copy/data/raw/adult_full_dataset.csv")
        original = next(c for c in ast.parse(source).body if isinstance(c, ast.ClassDef) and c.name == "FairnessEngine")
        original.body = [item for item in original.body if isinstance(item, ast.FunctionDef)
                         and item.name in {"__init__", "_prepare_data"}]
        namespace = {"np": np, "pd": pd, "StandardScaler": StandardScaler, "LabelEncoder": LabelEncoder,
                     "train_test_split": train_test_split, "RANDOM_STATE": 42}
        exec(compile(ast.Module([original], []), "v1.0-fyp:fairness_engine.py", "exec"), namespace)
        with pd.option_context("future.infer_string", False), redirect_stdout(io.StringIO()):
            df = pd.read_csv(io.BytesIO(csv), skipinitialspace=True,
                             na_values=["?", " ?", "? ", "NA", "N/A", ""])
            for col in df.select_dtypes(include="object").columns:
                df[col] = df[col].str.strip()
            engine = namespace["FairnessEngine"](df, "income", "race", "White", p.metadata["feature_names"][:-1],
                                                 random_state=42)
        self.assertEqual(engine.all_cols, p.metadata["feature_names"])
        self.assertEqual([*engine._feat_names, engine.protected_attribute], p.metadata["adb_feature_names"])
        for name, suffix in (("train", "train"), ("validation", "val"), ("test", "test")):
            part = p.parts[name]
            for actual, key in ((part.x, f"X_{suffix}"), (part.scaled, f"X_{suffix}_scaled"),
                                (part.y, f"y_{suffix}"), (part.a, f"prot_{suffix}")):
                np.testing.assert_array_equal(actual, getattr(engine, key), err_msg=key)

    def test_historical_and_d18_baseline_share_comparator_and_holdouts(self):
        p = fixture()
        with (patch.object(legacy, "capture_provenance", return_value={"fixture": 1}),
              patch.object(legacy, "_adversary", side_effect=fake_adb),
              patch.object(legacy, "_baseline", side_effect=fake_base) as base):
            historical, actual = legacy.run_historical(p, "RF")
            d18, balanced = legacy.run_historical(p, "RF", d18=True)
        self.assertEqual(historical["predictor_fit_attempts"], 3)
        self.assertEqual(d18["predictor_fit_attempts"], 1)
        self.assertEqual(base.call_count, 3)
        np.testing.assert_array_equal(base.call_args_list[1].args[3], actual["reweighing_weights"])
        self.assertIsNone(base.call_args_list[2].args[3])
        fit_rows = p.parts["train"].rows[base.call_args_list[2].args[2]]
        np.testing.assert_array_equal(fit_rows, balanced["d18_fit_ordinals"])
        self.assertEqual(d18["comparator_baseline_id"], historical["stages"]["baseline"]["run_id"])
        for name in ("validation", "test"):
            np.testing.assert_array_equal(actual[f"{name}_ordinals"], balanced[f"{name}_ordinals"])
        self.assertEqual(set(d18["stages"]), {"d18_baseline"})
        self.assertEqual(historical["stages"]["historical_guard"]["selected_stage"], "ceo_fnr")
        for cost in legacy.CONSTRAINTS:
            stage = historical["stages"]["ceo_" + cost]
            self.assertEqual(stage["identity"]["parent_id"], historical["stages"]["adb"]["parent_artifact_id"])
            self.assertEqual(stage["run_id"], legacy.canonical_hash(stage["identity"]))
        json.dumps(historical, allow_nan=False)
        json.dumps(d18, allow_nan=False)

    def test_support_guard_can_fall_back_while_raw_candidates_are_retained(self):
        p = fixture(120)
        with (patch.object(legacy, "capture_provenance", return_value={"fixture": 1}),
              patch.object(legacy, "_adversary", side_effect=fake_adb),
              patch.object(legacy, "_baseline", side_effect=fake_base)):
            meta, arrays = legacy.run_historical(p, "RF")
        self.assertEqual(meta["stages"]["historical_guard"]["selected_stage"], "reweighing")
        self.assertEqual(meta["stages"]["historical_guard"]["triggers"], ["support"])
        for cost in legacy.CONSTRAINTS:
            self.assertEqual(meta["stages"]["ceo_" + cost]["status"], "success")
            self.assertIn(f"ceo_{cost}_test_scores", arrays)

    def test_adb_failure_is_retained_without_retry_or_substituted_raw_outputs(self):
        p = fixture()
        def fail(prepared, family, weights, stage):
            stage["predictor_fit_attempts"] += 1
            raise RuntimeError("failed worker")
        with (patch.object(legacy, "capture_provenance", return_value={"fixture": 1}),
              patch.object(legacy, "_adversary", side_effect=fail) as adb,
              patch.object(legacy, "_baseline", side_effect=fake_base)):
            meta, arrays = legacy.run_historical(p, "RF")
        adb.assert_called_once()
        self.assertEqual(meta["stages"]["adb"]["status"], "failed")
        for cost in legacy.CONSTRAINTS:
            self.assertEqual(meta["stages"]["ceo_" + cost]["status"], "blocked")
            self.assertNotIn(f"ceo_{cost}_validation_labels", arrays)

    def test_fit_value_error_yields_explicit_majority_fallback(self):
        p = fixture(120)
        stage = {"predictor_fit_attempts": 0}
        with patch("sklearn.ensemble.RandomForestClassifier.fit", side_effect=ValueError("fixture fit failed")):
            out = legacy._baseline(p, "RF", np.arange(len(p.parts["train"].rows)), None, stage)
        self.assertEqual(stage["majority_fallback"]["reason"], "fixture fit failed")
        self.assertEqual(stage["predictor_fit_attempts"], 1)
        for labels, scores in out.values():
            self.assertTrue(np.all(labels == 0))
            self.assertTrue(np.all(scores == .5))

    def test_refuses_unknown_dataset_seed_and_d18_dataset(self):
        for dataset, seed in (("german", 47), ("adult", True), ("unknown", 42)):
            with self.assertRaises(ValueError):
                legacy.prepare_historical("/unread", dataset, seed)
        p = fixture()
        p.metadata["dataset"] = "german"
        with self.assertRaisesRegex(ValueError, "D18"):
            legacy.run_historical(p, "RF", d18=True)
