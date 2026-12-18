"""Independent preprocessing and lineage replay on synthetic training and holdout data."""
from copy import deepcopy
import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.artifacts import canonical_hash
from scripts import legacy_compatibility as legacy
from scripts import legacy_training_audit as audit
from scripts import legacy_training_preprocessing as adapter
from scripts.legacy_favorable_labels import PreparedFavorable
from scripts.legacy_rung_protocol import partition_record


def fixture():
    ids = np.arange(120)
    ly, group = ids % 2, ids // 2 % 2
    y = 1 - ly
    splits = {"train": ids[:12], "validation": ids[12:112], "test": ids[112:]}
    raw_hash = "a" * 64
    target = {"column": "credit", "allowed_values": ["0", "1"], "favorable_values": ["0"]}
    spec = {"dataset_id": "german", "raw_sha256": raw_hash, "expected_rows": len(ids),
            "feature_columns": ["code", "value"], "numeric_features": ["value"],
            "categorical_features": ["code"], "protected_source_columns": ["age", "age_binary"],
            "target": target, "source_files": [{"file": "fixture", "sha256": raw_hash}]}
    data = pd.DataFrame({"code": np.array(["new"] * len(ids), dtype=object),
                         "value": np.arange(len(ids), dtype=float) + 3})
    data.iloc[:12, 0] = ["b", "a", "b", "a", "a", "b", "a", "b", None, None, None, None]
    data.iloc[[0, 2, 12, 119], 1] = np.nan
    # Median of ten observed train values differs from both the train mean and the full-data median.
    data.iloc[6, 1] = 100.
    raw, fav = [partition_record(raw_hash, splits, labels, group) for labels in (ly, y)]
    protocol = {"bindings": {"german/42": {name: {"split_seed": 42, "split_manifest_id": None,
                                                 "partition_id": r["partition_id"]} for name, r in (
                        ("historical", raw), ("favorable_labels", fav), (adapter.RUNG, fav))}},
                "partitions": {r["partition_id"]: r for r in (raw, fav)}}
    protocol["report_id"] = canonical_hash(protocol)
    names = ["code", "value", "age_binary"]
    shape = {p: [len(r), 3] for p, r in splits.items()}
    original = {"dataset": "german", "legacy_seed": 42, "rung": "favorable_labels",
                "data_sha256": raw_hash, "source_reconstructed_sha256": raw_hash,
                "source_sha256": {"fixture": raw_hash}, "spec_sha256": "c" * 64, "rung_protocol_sha256": "e" * 64,
                "historical_partition_id": raw["partition_id"], "partition_id": fav["partition_id"],
                "partition_ordinals_sha256": fav["partition_ordinals_sha256"], "partition_rows": {p: len(r) for p, r in splits.items()},
                "feature_names": names, "adb_feature_names": ["x0", "x1", "x2", "age_binary"],
                "target_column": "credit", "target_mapping": target, "protected_attribute": "age_binary",
                "matrix_shapes": shape, "full_data_imputation": {}, "full_data_label_encoder_classes": {"code": ["a", "b", "new"]},
                "training_scaler_mean": [0., 0., 0.], "training_scaler_scale": [1., 1., 1.],
                "adb_subprocess_sha256": hashlib.sha256(b"fixture").hexdigest()}
    source = ly.astype(str)
    parts = {p: legacy.Partition(r.copy(), np.zeros(shape[p]), np.zeros(shape[p]), y[r], group[r])
             for p, r in splits.items()}
    parent = PreparedFavorable(parts, original, b"fixture", {p: ly[r] for p, r in splits.items()},
                               {p: source[r] for p, r in splits.items()})
    controlled_groups = group.copy()
    controlled_groups[2] = 0  # A source-age boundary changes only at the later German age rung.
    canonical = SimpleNamespace(dataset_id="german", frame=data, groups=controlled_groups, labels=y,
                                sample_ids=np.array([f"german:{raw_hash[:12]}:{i:06d}" for i in ids]),
                                metadata={"raw_sha256": raw_hash, "source_sha256": {"fixture": raw_hash},
                                          "original_labels": source.tolist()})
    account = {"legacy_seed": 42, "partition_rows": original["partition_rows"], "train_label_counts": {"0": 6, "1": 6},
               "partition_ordinals_sha256": raw["partition_ordinals_sha256"], "validation_group_counts": {"0": 50, "1": 50}}
    return parent, canonical, spec, protocol, account, (ly, group)


class TrainingAuditTests(unittest.TestCase):
    def setUp(self):
        self.parent, self.data, self.spec, self.protocol, self.account, self.vectors = fixture()
        self.prepared = adapter.apply_training_preprocessing(self.parent, self.data.frame, self.spec)

    def verify(self):
        return audit.audit_training_preparation(self.prepared, self.parent, self.data, self.spec, self.protocol)

    def test_reproduces_train_modes_medians_scaler_unknowns_and_ordered_hashes(self):
        result = self.verify()
        state = self.prepared.metadata["fit_state"]
        self.assertEqual(state["categorical_modes"], {"code": "a"})
        self.assertEqual(state["ordinal_categories"]["code"], ["a", "b"])
        self.assertEqual(state["numeric_medians"]["value"], np.nanmedian(self.data.frame.value[:12]))
        self.assertEqual(result["partition_diagnostics"]["validation"]["unknown_category_counts"]["code"], 100)
        self.assertEqual(result["partition_diagnostics"]["test"]["missing_counts"]["value"], 1)
        self.assertEqual(state["training_scaler"]["mean"][-1], .5)
        self.assertTrue(np.all(self.prepared.parts["validation"].x[:, 0] == -1))

    def test_rejects_forged_fit_digest_with_holdout_values_and_changed_count(self):
        meta = self.prepared.metadata
        state = meta["fit_state"]
        old = deepcopy(state)
        state["ordinal_categories"]["code"].append("new")
        state["numeric_medians"]["value"] = float(np.nanmedian(self.data.frame.value))
        meta["fit_state_id"] = canonical_hash(state)
        with self.assertRaisesRegex(ValueError, "Fitted training state"):
            self.verify()
        meta["fit_state"], meta["fit_state_id"] = old, canonical_hash(old)
        meta["partition_diagnostics"]["validation"]["unknown_category_counts"]["code"] -= 1
        with self.assertRaisesRegex(ValueError, "counts differ"):
            self.verify()

    def test_rejects_changed_input_or_output_matrix_and_reordered_frame(self):
        self.prepared.parts["test"].scaled[0, 0] += .5
        with self.assertRaisesRegex(ValueError, "Prepared test"):
            self.verify()
        self.prepared.parts["test"].scaled[0, 0] -= .5
        self.prepared.metadata["matrix_sha256"]["train"]["x"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "matrix hashes"):
            self.verify()
        self.data.frame = self.data.frame.iloc[::-1]
        with self.assertRaisesRegex(ValueError, "predictor schema"):
            self.verify()

    def test_rejects_changed_german_group_or_resurrected_global_encoder(self):
        group = self.prepared.parts["train"].a.copy()
        self.prepared.parts["train"].a = self.data.groups[self.prepared.parts["train"].rows]
        with self.assertRaisesRegex(ValueError, "train_a"):
            self.verify()
        self.prepared.parts["train"].a = group
        self.prepared.metadata["full_data_label_encoder_classes"] = {"code": ["a", "b", "new"]}
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.verify()

    def test_saved_predictions_replay_with_real_rung_identity_and_guard(self):
        def predict():
            return {p: (v.y.copy(), np.where(v.y, .853, .143)) for p, v in self.prepared.parts.items() if p != "train"}

        def predictor(*args):
            args[-1]["predictor_fit_attempts"] += 1
            return predict()

        with (patch.object(adapter, "capture_provenance", return_value={}),
              patch.object(legacy, "_baseline", side_effect=predictor),
              patch.object(legacy, "_adversary", side_effect=predictor),
              patch.object(legacy, "_ceo", side_effect=lambda *args: predict())):
            meta, arrays = adapter.run_training_preprocessing(self.prepared, "RF")

        def verify():
            with patch.object(audit, "capture_provenance", return_value={}):
                return audit.audit_training_outputs(meta, arrays, self.account, self.protocol, legacy_vectors=self.vectors,
                                                    canonical_data=self.data, spec=self.spec, spec_sha256="c" * 64,
                                                    protocol_sha256="e" * 64, favorable_preparation=self.parent.metadata)
        metrics, summary = verify()
        self.assertEqual(summary["status_counts"], {"success": 7})
        self.assertEqual(metrics["baseline"]["test"]["overall"]["metrics"]["accuracy"]["value"], 1.)
        meta["stages"]["baseline"]["identity"]["rung"] = "favorable_labels"
        with self.assertRaisesRegex(ValueError, "run identity"):
            verify()
        meta["stages"]["baseline"]["identity"]["rung"] = adapter.RUNG
        meta["stages"]["historical_guard"]["selected_stage"] = "reweighing"
        with self.assertRaisesRegex(ValueError, "guard selection"):
            verify()


if __name__ == "__main__":
    unittest.main()
