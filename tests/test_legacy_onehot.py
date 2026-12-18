"""Verify the final Track L representation using a row-aligned synthetic COMPAS source."""
from dataclasses import replace
import hashlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash
from research.data import prepare_frame
from research.splits import make_split_manifest, split_indices
from scripts import legacy_compatibility as legacy
from scripts import legacy_joint_split as joint
from scripts import legacy_onehot as onehot
from scripts import legacy_separated_rng as rng
from scripts.legacy_favorable_labels import PreparedFavorable
from scripts.legacy_rung_protocol import partition_record
from tests.test_legacy_training_pipeline import synthetic_favorable_predecessor


def synthetic_joint_predecessor(held_out_value="exclusive"):
    """Plant unknown/missing values, then reconstruct all preceding preparations from the resulting CSV."""
    old, original, spec, *_ = synthetic_favorable_predecessor()
    rows = split_indices(make_split_manifest(original, 2000), original)
    raw = original.frame.copy()
    raw["id"] = np.arange(len(raw))
    raw["race"] = np.where(original.groups, "Caucasian", "Other")
    raw["two_year_recid"] = 1 - original.labels
    for p in legacy.PARTITIONS:
        raw.loc[rows[p][1], "sector"] = np.nan
        raw.loc[rows[p][2], "signal"] = np.nan
        if p != "train":
            raw.loc[rows[p][0], "sector"] = f"{held_out_value}_{p}"
    csv = raw.to_csv(index=False, lineterminator="\n").encode()
    digest = hashlib.sha256(csv).hexdigest()
    spec = {**spec, "expected_columns": list(raw), "raw_sha256": digest,
            "source_files": [{"file": "fixture.csv", "sha256": digest}]}
    frame = pd.read_csv(io.BytesIO(csv), dtype=str, keep_default_na=False)
    data = prepare_frame("compas", frame, spec)
    config = {"feature_columns": spec["feature_columns"], "target_column": "two_year_recid",
              "protected_attribute": "race", "privileged_value": "Caucasian", "favorable_value": None}
    parts, historical = legacy._prepare_csv(csv, config, "compas", 42)
    historical["adb_subprocess_sha256"] = old.metadata["adb_subprocess_sha256"]
    ordinal_rows = {p: part.rows for p, part in parts.items()}
    record = partition_record(digest, ordinal_rows, data.labels, data.groups)
    meta = {**historical, "rung": "favorable_labels", "historical_partition_id": historical["partition_id"],
            "historical_preparation_id": canonical_hash(historical), "partition_id": record["partition_id"],
            "favorable_value": "0", "target_mapping": spec["target"], "source_sha256": data.metadata["source_sha256"],
            "spec_sha256": canonical_hash(spec), "source_reconstructed_sha256": digest, "label_transition": "complemented"}
    favorable = PreparedFavorable({p: replace(part, y=data.labels[part.rows]) for p, part in parts.items()},
                                  meta, old.adb_script, {p: part.y.copy() for p, part in parts.items()},
                                  {p: frame["two_year_recid"].to_numpy(dtype=str)[ix] for p, ix in ordinal_rows.items()})
    training = rng.single.training.apply_training_preprocessing(favorable, data.frame, spec)
    previous = rng.apply_separated_rng(rng.single.apply_single_protected(training))
    manifest = make_split_manifest(data, 2000)
    return joint.apply_joint_split(previous, data, spec, manifest), data, spec, manifest


class OneHotPreparationTests(unittest.TestCase):
    def test_raw_training_fit_and_protected_boundary_on_exact_joint_rows(self):
        parent, data, spec, manifest = synthetic_joint_predecessor()
        with patch.object(legacy, "_run_stage", side_effect=AssertionError("Unexpected predictor fit")):
            prepared = onehot.apply_onehot(parent, data, spec, manifest)
        old = parent.metadata
        m, state = prepared.metadata, prepared.metadata["fit_state"]
        vocab = sorted(data.frame.iloc[parent.parts["train"].rows]["sector"].dropna().unique())
        self.assertEqual(state["onehot_categories"], {"sector": vocab})
        self.assertEqual(state["onehot_blocks"]["sector"], {"start": 0, "stop": len(vocab)})
        self.assertEqual(m["source_feature_names"], ["sector", "signal", "race"])
        self.assertEqual(m["feature_names"], [*(f"categorical__sector_{v}" for v in vocab), "signal", "race"])
        self.assertEqual(m["previous_preparation_id"], parent.prepared_id)
        self.assertEqual(m["partition_id"], old["partition_id"])
        self.assertEqual(m["split_manifest_id"], manifest["manifest_id"])
        self.assertEqual(m["rng_seeds"], {"split_seed": 2000, "training_seed": 1000, "adb_training_seed": 1000,
                                         "prediction_seed": 3000})
        self.assertEqual(m["partition_diagnostics"], old["partition_diagnostics"])
        self.assertEqual(state["numeric_medians"], old["fit_state"]["numeric_medians"])
        self.assertEqual(state["categorical_modes"], old["fit_state"]["categorical_modes"])
        self.assertEqual(state["unknown_encoding"], "all_zero")
        mode = state["categorical_modes"]["sector"]
        scaler = StandardScaler().fit(prepared.parts["train"].x)
        self.assertEqual(state["training_scaler"]["var"], scaler.var_.tolist())
        worker = rng._checked_worker(prepared)
        for p, part in prepared.parts.items():
            codes = data.frame.iloc[part.rows]["sector"].fillna(mode).to_numpy()
            indicators = np.column_stack([codes == value for value in vocab])
            np.testing.assert_array_equal(part.x[:, :len(vocab)], indicators)
            if p != "train":
                self.assertFalse(indicators[0].any())
                self.assertEqual(old["partition_diagnostics"][p]["unknown_category_counts"]["sector"], 1)
            self.assertEqual(part.x[1, vocab.index(mode)], 1)
            self.assertEqual(part.x[2, -2], state["numeric_medians"]["signal"])
            np.testing.assert_array_equal(part.x[:, -2:], parent.parts[p].x[:, -2:])
            np.testing.assert_array_equal(part.scaled, scaler.transform(part.x))
            np.testing.assert_array_equal(worker.parts[p].scaled, part.scaled[:, :-1])
            np.testing.assert_array_equal(part.rows, parent.parts[p].rows)
            np.testing.assert_array_equal(part.a, data.groups[part.rows])
            np.testing.assert_array_equal(part.y, data.labels[part.rows])
            np.testing.assert_array_equal(prepared.legacy_labels[p], 1 - part.y)
            np.testing.assert_array_equal(prepared.source_labels[p], (1 - part.y).astype(str))
        self.assertEqual(m["adb_boundary"]["protected_feature_index"], len(m["feature_names"]) - 1)
        self.assertEqual(m["adb_feature_names"], [*(f"x{i}" for i in range(len(vocab) + 1)), "race"])
        self.assertNotEqual(prepared.prepared_id, parent.prepared_id)
        self.assertEqual(canonical_hash(m), prepared.prepared_id)

    def test_unseen_held_out_values_do_not_enter_training_vocabulary_or_scaler(self):
        first = onehot.apply_onehot(*synthetic_joint_predecessor("first"))
        second = onehot.apply_onehot(*synthetic_joint_predecessor("second"))
        self.assertNotEqual(first.metadata["data_sha256"], second.metadata["data_sha256"])
        self.assertEqual(first.metadata["fit_state"], second.metadata["fit_state"])
        self.assertEqual(first.metadata["matrix_sha256"], second.metadata["matrix_sha256"])
        self.assertEqual(first.metadata["adb_boundary_id"], second.metadata["adb_boundary_id"])

    def test_mutated_parent_targets_and_alternate_manifest_rejected_before_fit(self):
        parent, data, spec, manifest = synthetic_joint_predecessor()
        altered = make_split_manifest(data, 2001)
        source = {p: v.copy() for p, v in parent.source_labels.items()}
        source["validation"][0] = "unknown"
        with patch.object(onehot, "fit_preprocessor") as fit:
            with self.assertRaisesRegex(ValueError, "preceding split"):
                onehot.apply_onehot(parent, data, spec, altered)
            with self.assertRaisesRegex(ValueError, "predecessor groups or targets"):
                onehot.apply_onehot(replace(parent, source_labels=source), data, spec, manifest)
            parent.parts["train"].x[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "predictor matrix differs"):
                onehot.apply_onehot(parent, data, spec, manifest)
            fit.assert_not_called()
